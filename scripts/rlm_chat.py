"""
Chat with a Reverse Language Model (LEDOM).

LEDOM generates text that comes BEFORE your input (it predicts past tokens
from future tokens). You type a sentence — the model fills in what would
have led up to it.

Usage:
  python -m scripts.rlm_chat
  python -m scripts.rlm_chat -p "the end of the story"

Expects a checkpoint trained with `scripts/base_train.py --reverse` under
`$LEDOM_BASE_DIR/rlm_checkpoints/<model-tag>`.
"""

import argparse

import torch

from ledom.common import compute_init, autodetect_device_type, COMPUTE_DTYPE
from ledom.checkpoint_manager import load_model


parser = argparse.ArgumentParser(description="Chat with LEDOM, a reverse language model.")
parser.add_argument("-g", "--model-tag", type=str, default="rlm-d34", help="LEDOM model tag (rlm_checkpoints/<tag>)")
parser.add_argument("-s", "--step", type=int, default=None, help="Checkpoint step to load (default: last)")
parser.add_argument("-p", "--prompt", type=str, default="", help="Single-prompt mode (no interactive loop)")
parser.add_argument("-t", "--temperature", type=float, default=0.8)
parser.add_argument("-k", "--top-k", type=int, default=50)
parser.add_argument("-n", "--max-tokens", type=int, default=128)
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
args = parser.parse_args()

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
_, _, _, _, device = compute_init(device_type)
model, tokenizer, _ = load_model("rlm", device, phase="eval", model_tag=args.model_tag, step=args.step)
bos = tokenizer.get_bos_token_id()


@torch.inference_mode()
def generate_reverse(prompt_text, max_tokens, temperature, top_k):
    """
    1. Tokenize the prompt (without BOS).
    2. Reverse the tokens — LEDOM was trained on reversed documents, so feeding
       the prompt in reversed order conditions the model on "the ending".
    3. Prepend BOS and run causal autoregression.
    4. The model generates reversed tokens that continue the reversed document;
       in reading order, these are the tokens that come BEFORE the prompt.
    5. Reverse the full sequence back to normal reading order.
    """
    prompt_tokens = tokenizer.encode(prompt_text)
    reversed_prompt = prompt_tokens[::-1]
    input_ids = [bos] + reversed_prompt

    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    rng = torch.Generator(device=device)
    rng.manual_seed(42)

    generated = []
    for _ in range(max_tokens):
        logits = model(ids)[:, -1, :]

        if temperature == 0:
            next_token = torch.argmax(logits, dim=-1).item()
        else:
            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                vals, idx = torch.topk(logits, k, dim=-1)
                vals = vals / temperature
                probs = torch.nn.functional.softmax(vals, dim=-1)
                choice = torch.multinomial(probs, num_samples=1, generator=rng)
                next_token = idx.gather(1, choice).item()
            else:
                logits = logits / temperature
                probs = torch.nn.functional.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1, generator=rng).item()

        if next_token == bos:  # document boundary
            break
        generated.append(next_token)
        ids = torch.cat([ids, torch.tensor([[next_token]], dtype=torch.long, device=device)], dim=1)

    full_reversed = reversed_prompt + generated
    full_normal = full_reversed[::-1]
    return tokenizer.decode(full_normal)


print("\nLEDOM Chat — Reverse Language Model")
print("-" * 50)
print("Your input is the ENDING. The model generates what comes BEFORE it.")
print("Type 'quit' to exit.")
print("-" * 50)

while True:
    if args.prompt:
        user_input = args.prompt
    else:
        try:
            user_input = input("\nEnding: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

    if user_input.lower() in ("quit", "exit"):
        print("Goodbye!")
        break
    if not user_input:
        continue

    print(f"\n[Input ending] {user_input}")
    print("[Generating prefix...]")
    print(f"\n>>> {generate_reverse(user_input, args.max_tokens, args.temperature, args.top_k)}")

    if args.prompt:
        break
