"""
Bidirectional scoring utilities for LEDOM (arXiv:2507.01335).

Notation (from the paper):
  x = prompt / query (e.g. a math problem)
  y = response / candidate solution
  P_F(y | x) = forward-model likelihood of the response given the prompt
  P_R(x | y) = reverse-model posterior of the prompt given the response

The reverse model was trained on token-reversed documents, so to evaluate
P_R(x | y) we feed the *fully reversed* concatenation `[y^R; x^R]` into the
same causal transformer and read per-token log-probs over the x^R positions.
By the reverse chain rule (Eq. 6 in the paper):

  log P_R(x | y) = sum_t log P_R(x_t | x_{t+1:T}, y ; theta_RLM)

The **bidirectional score** (Eq. 7 in the paper) is a convex combination in
log-space:

  log S(x, y) = (1 - lambda) * log P_F(y | x) + lambda * log P_R(x | y)

By Bayes' theorem this equals `log P(y|x) - lambda * log P(y) + const`, i.e.
noisy-channel decoding: the second term penalizes generic, prompt-independent
responses. We prove in the paper that when a hallucinated response exhibits
posterior degradation (lower P_R(x|y) than a correct response with comparable
P_F), the bidirectional score prefers the correct one.

All functions in this module are batched (per-candidate) and length-normalized
log-probabilities — "average log P per token". This keeps sums on comparable
scales when candidates have very different lengths, which matters a lot for
mathematical reasoning where wrong chains are often longer.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


# -----------------------------------------------------------------------------
@dataclass
class ReverseRewardConfig:
    """Knobs for the bidirectional score. Defaults match the paper."""
    lambda_: float = 0.4       # in [0, 1], contribution of the reverse posterior
    length_normalize: bool = True   # average log-probs per token before mixing
    dtype: torch.dtype = torch.bfloat16


# -----------------------------------------------------------------------------
@torch.inference_mode()
def _logp_at_targets(model, input_ids):
    """
    Teacher-forced per-token log-probabilities for a single sequence.

    Args:
        model: callable returning logits of shape (B, T, V) given input_ids.
        input_ids: LongTensor of shape (1, T), one sequence.

    Returns:
        Tensor of shape (T - 1,), `log_prob[i] = log P(input_ids[i+1] | input_ids[:i+1])`.
    """
    assert input_ids.dim() == 2 and input_ids.size(0) == 1
    logits = model(input_ids)                          # (1, T, V)
    logits = logits[0]                                 # (T, V)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = input_ids[0, 1:]                         # (T - 1,)
    return log_probs[:-1].gather(-1, targets.unsqueeze(-1)).squeeze(-1)


# -----------------------------------------------------------------------------
@torch.inference_mode()
def forward_logprob(flm, tokenizer, prompt_tokens, response_tokens,
                    device=None, length_normalize=True):
    """
    Compute `log P_F(response | prompt)` under a forward LM.

    The model sees `[BOS, prompt, response]` and we sum the log-probabilities
    over the response tokens only. `length_normalize` divides by `len(response)`.
    """
    device = device if device is not None else flm.get_device()
    bos = tokenizer.get_bos_token_id()
    seq = [bos] + list(prompt_tokens) + list(response_tokens)
    ids = torch.tensor([seq], dtype=torch.long, device=device)
    logp = _logp_at_targets(flm, ids)                  # (len(seq) - 1,)
    m, n = len(prompt_tokens), len(response_tokens)
    # targets at positions [0..len(seq)-2] correspond to seq[1..len(seq)-1]
    # response targets sit at positions [m..m+n-1]
    response_logp = logp[m:m + n]
    total = response_logp.sum().item()
    if length_normalize and n > 0:
        return total / n
    return total


@torch.inference_mode()
def reverse_logprob(rlm, tokenizer, prompt_tokens, response_tokens,
                    device=None, length_normalize=True):
    """
    Compute `log P_R(prompt | response)` under the reverse LM (LEDOM).

    The RLM processes the token-reversed concatenation `[BOS, y^R, x^R]`:
    reading order `[prompt, response]` becomes reverse order `[y^R, x^R]`.
    We sum log-probabilities over the x^R portion (the prompt tokens).
    """
    device = device if device is not None else rlm.get_device()
    bos = tokenizer.get_bos_token_id()
    # Reverse each side; concatenate response_reversed + prompt_reversed,
    # prepend BOS (matches the format the RLM was trained on).
    reversed_body = list(reversed(response_tokens)) + list(reversed(prompt_tokens))
    seq = [bos] + reversed_body
    ids = torch.tensor([seq], dtype=torch.long, device=device)
    logp = _logp_at_targets(rlm, ids)                  # (len(seq) - 1,)
    m, n = len(prompt_tokens), len(response_tokens)
    # targets positions: resp_rev at [0..n-1], prompt_rev at [n..n+m-1]
    prompt_logp = logp[n:n + m]
    total = prompt_logp.sum().item()
    if length_normalize and m > 0:
        return total / m
    return total


# -----------------------------------------------------------------------------
@dataclass
class Scored:
    """A single candidate with forward, reverse, and combined log scores."""
    response_tokens: list
    log_forward: float
    log_reverse: float

    def bidirectional(self, lambda_):
        return (1.0 - lambda_) * self.log_forward + lambda_ * self.log_reverse


def score_candidates(flm, rlm, tokenizer, prompt_tokens, candidates,
                     config=None, device=None):
    """
    Score a batch of response candidates with both models.

    Args:
        flm: forward LM (callable like `flm(ids) -> logits`).
        rlm: reverse LM (callable like `rlm(ids) -> logits`), trained with
             `--reverse` on the same tokenizer.
        tokenizer: any tokenizer exposing `get_bos_token_id()`.
        prompt_tokens: list[int], the token ids of the prompt x.
        candidates: list[list[int]], each entry is a response y's tokens
                    (NOT including BOS or the prompt).
        config: `ReverseRewardConfig`.
        device: optional torch device (defaults to `flm.get_device()`).

    Returns:
        list[Scored], same order as `candidates`.
    """
    config = config or ReverseRewardConfig()
    out = []
    for y in candidates:
        lf = forward_logprob(flm, tokenizer, prompt_tokens, y,
                             device=device, length_normalize=config.length_normalize)
        lr = reverse_logprob(rlm, tokenizer, prompt_tokens, y,
                             device=device, length_normalize=config.length_normalize)
        out.append(Scored(response_tokens=list(y), log_forward=lf, log_reverse=lr))
    return out


def best_of_n(flm, rlm, tokenizer, prompt_tokens, candidates,
              config=None, device=None):
    """Pick the candidate with the highest bidirectional score (Eq. 7)."""
    config = config or ReverseRewardConfig()
    scored = score_candidates(flm, rlm, tokenizer, prompt_tokens, candidates,
                              config=config, device=device)
    best = max(scored, key=lambda s: s.bidirectional(config.lambda_))
    return best, scored
