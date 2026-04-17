"""
Engine for efficient inference of LEDOM (and FLM) models.

The engine knows nothing about direction: it simply runs a decoder-only
transformer with a flash-attention KV cache. LEDOM is a regular causal LM
that was trained on token-reversed documents, so inference uses the exact
same code path as the forward LM.

Works around token sequences:
- The user sends a list of token ids to the engine
- The engine yields sampled token ids until max_tokens or a stop token is hit

Tool use / calculator logic was removed in the LEDOM release; see the upstream
nanochat repo by @karpathy if you need it.
"""

import torch
import torch.nn.functional as F
from ledom.common import compute_init, autodetect_device_type
from ledom.checkpoint_manager import load_model


# -----------------------------------------------------------------------------
class KVCache:
    """
    KV Cache designed for Flash Attention 3's flash_attn_with_kvcache API.

    - Tensors are (B, T, H, D) (FA3's native layout)
    - FA3 updates the cache in-place during flash_attn_with_kvcache
    - Position tracked per batch element via cache_seqlens tensor
    """

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        self.k_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.v_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        self.prev_embedding = None  # smear state

    def reset(self):
        self.cache_seqlens.zero_()
        self.prev_embedding = None

    def get_pos(self):
        return self.cache_seqlens[0].item()

    def get_layer_cache(self, layer_idx):
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def advance(self, num_tokens):
        self.cache_seqlens += num_tokens

    def prefill(self, other):
        assert self.get_pos() == 0, "Cannot prefill a non-empty KV cache"
        assert self.n_layers == other.n_layers and self.n_heads == other.n_heads and self.head_dim == other.head_dim
        assert self.max_seq_len >= other.max_seq_len
        other_pos = other.get_pos()
        self.k_cache[:, :, :other_pos, :, :] = other.k_cache[:, :, :other_pos, :, :]
        self.v_cache[:, :, :other_pos, :, :] = other.v_cache[:, :, :other_pos, :, :]
        self.cache_seqlens.fill_(other_pos)
        if other.prev_embedding is not None:
            self.prev_embedding = other.prev_embedding.expand(self.batch_size, -1, -1).clone()


# -----------------------------------------------------------------------------
@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    """Sample a single next token from logits (B, vocab_size). Returns (B, 1)."""
    assert temperature >= 0.0, "temperature must be non-negative"
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        vals, idx = torch.topk(logits, k, dim=-1)
        vals = vals / temperature
        probs = F.softmax(vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=rng)
        return idx.gather(1, choice)
    else:
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=rng)


# -----------------------------------------------------------------------------
class Engine:
    """
    Batched sampling engine with a shared prefill.
    Used for Best-of-N generation against both the FLM (producing candidates)
    and the RLM (for teacher-forced scoring, see `ledom.reverse_scoring`).
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.bos = tokenizer.get_bos_token_id()

    @torch.inference_mode()
    def generate(self, tokens, num_samples=1, max_tokens=None, temperature=1.0, top_k=None, seed=42,
                 stop_tokens=None):
        """
        Stream-generate `num_samples` parallel continuations.
        `stop_tokens` is an optional set of token ids that mark end-of-generation.
        """
        assert isinstance(tokens, list) and isinstance(tokens[0], int), "expecting list of ints"
        device = self.model.get_device()
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)

        stop_tokens = set(stop_tokens) if stop_tokens is not None else {self.bos}

        m = self.model.config
        kv_model_kwargs = {"num_heads": m.n_kv_head, "head_dim": m.n_embd // m.n_head, "num_layers": m.n_layer}

        # 1) Batch-1 prefill of the prompt
        kv_cache_prefill = KVCache(batch_size=1, seq_len=len(tokens), device=device, dtype=dtype, **kv_model_kwargs)
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        logits = self.model.forward(ids, kv_cache=kv_cache_prefill)
        logits = logits[:, -1, :].expand(num_samples, -1)

        # 2) Clone prefill into a wider KV cache for num_samples parallel rollouts
        kv_length_hint = (len(tokens) + max_tokens) if max_tokens is not None else m.sequence_len
        kv_cache_decode = KVCache(batch_size=num_samples, seq_len=kv_length_hint, device=device, dtype=dtype, **kv_model_kwargs)
        kv_cache_decode.prefill(kv_cache_prefill)
        del kv_cache_prefill

        # 3) Rollout
        completed = [False] * num_samples
        num_generated = 0
        while True:
            if max_tokens is not None and num_generated >= max_tokens:
                break
            if all(completed):
                break

            next_ids = sample_next_token(logits, rng, temperature, top_k)
            sampled = next_ids[:, 0].tolist()

            token_column = []
            for i in range(num_samples):
                token = sampled[i]
                token_column.append(token)
                if token in stop_tokens:
                    completed[i] = True

            yield token_column, completed.copy()
            num_generated += 1

            ids = torch.tensor(token_column, dtype=torch.long, device=device).unsqueeze(1)
            logits = self.model.forward(ids, kv_cache=kv_cache_decode)[:, -1, :]

    def generate_batch(self, tokens, num_samples=1, **kwargs):
        """Non-streaming: return the final token sequences (prompt + completion)."""
        results = [tokens.copy() for _ in range(num_samples)]
        completed = [False] * num_samples
        for token_column, completed_flags in self.generate(tokens, num_samples, **kwargs):
            for i, tok in enumerate(token_column):
                if not completed[i]:
                    completed[i] = completed_flags[i]
                    if not completed[i]:
                        results[i].append(tok)
            if all(completed):
                break
        return results


if __name__ == "__main__":
    """Smoke test: compare naive model.generate() vs. Engine.generate()."""
    import time
    device_type = autodetect_device_type()
    _, _, _, _, device = compute_init(device_type)
    model, tokenizer, _ = load_model("base", device, phase="eval")
    bos = tokenizer.get_bos_token_id()
    prompt_tokens = tokenizer.encode("The chemical formula of water is", prepend=bos)

    kwargs = dict(max_tokens=64, temperature=0.0)
    # naive
    torch.cuda.synchronize()
    t0 = time.time()
    ref_tokens = list(model.generate(prompt_tokens, **kwargs))
    torch.cuda.synchronize()
    print(f"Reference time: {time.time()-t0:.2f}s")

    # engine
    engine = Engine(model, tokenizer)
    torch.cuda.synchronize()
    t0 = time.time()
    gen_tokens = []
    for token_column, _ in engine.generate(prompt_tokens, num_samples=1, **kwargs):
        gen_tokens.append(token_column[0])
    torch.cuda.synchronize()
    print(f"Engine time: {time.time()-t0:.2f}s")

    for i, (a, b) in enumerate(zip(ref_tokens, gen_tokens)):
        if a != b:
            print(f"Mismatch at {i}: {a} != {b}")
            break
    print(f"Match: {ref_tokens == gen_tokens}")
