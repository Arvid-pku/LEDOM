"""
Reverse Reward inference (arXiv:2507.01335, Section 5).

Two strategies are implemented:

1. **Response-level Best-of-N reranking**:
   Sample N candidates from the FLM, then pick the one that maximises the
   bidirectional score
       log S(x, y) = (1 - lambda) * log P_F(y|x) + lambda * log P_R(x|y)
   See Eq. (7) in the paper.

2. **Step-wise beam search**:
   Decompose each response into "reasoning steps" separated by blank lines.
   At every step, expand each beam by `n` FLM samples, score all candidates
   with the bidirectional score, keep the top-`k`. Terminate a beam when it
   emits `\\boxed{...}` (Appendix D.4 of the paper). See Algorithm 1.

Example:

    python -m scripts.reverse_reward \\
        --flm-tag d18-flm --rlm-tag d18-rlm \\
        --benchmark gsm8k --strategy best_of_n \\
        --n 64 --lambda 0.4 --temperature 0.7 --max-per-task 200

    python -m scripts.reverse_reward \\
        --flm-tag d18-flm --rlm-tag d18-rlm \\
        --benchmark math --strategy beam \\
        --k 4 --n 3 --lambda 0.4 --max-per-task 100
"""

import argparse
import os
import re
import time

import torch

from ledom.common import compute_init, compute_cleanup, print0, autodetect_device_type
from ledom.checkpoint_manager import load_model
from ledom.engine import Engine
from ledom.reverse_scoring import (
    ReverseRewardConfig,
    forward_logprob,
    reverse_logprob,
    best_of_n,
)


# -----------------------------------------------------------------------------
BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
STEP_SEP = "\n\n"


def extract_boxed(text):
    """Return the last `\\boxed{...}` contents, or None."""
    matches = BOXED_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return None


def extract_final_answer(text, benchmark):
    """Benchmark-specific final-answer extraction."""
    if benchmark == "math":
        return extract_boxed(text)
    if benchmark == "gsm8k":
        # GSM8K reference answers follow a `#### NUM` marker.
        m = re.search(r"####\s*(-?[0-9\.\,]+)", text)
        if m:
            return m.group(1).replace(",", "").strip()
        return extract_boxed(text)
    return extract_boxed(text)


# -----------------------------------------------------------------------------
def render_prompt(problem, benchmark):
    """Minimal forward-facing prompts. Few-shot prompting is handled elsewhere."""
    if benchmark == "gsm8k":
        return (
            "Problem: " + problem.strip() + "\n"
            "Solution: Let's think step by step.\n"
        )
    if benchmark == "math":
        return (
            "Problem: " + problem.strip() + "\n"
            "Solution: Please reason step by step, and put your final answer within \\boxed{}.\n"
        )
    return problem.strip() + "\n"


# -----------------------------------------------------------------------------
def sample_candidates(engine, prompt_tokens, *, n, max_tokens, temperature, top_k, seed, stop_tokens=None):
    """Sample `n` completions from the FLM. Returns list[list[int]] of new tokens only."""
    results = engine.generate_batch(
        prompt_tokens, num_samples=n,
        max_tokens=max_tokens, temperature=temperature, top_k=top_k, seed=seed,
        stop_tokens=stop_tokens,
    )
    completions = [r[len(prompt_tokens):] for r in results]
    return completions


# -----------------------------------------------------------------------------
def run_best_of_n(problem, gold_answer, benchmark,
                  flm, rlm, tokenizer, engine, cfg, device,
                  n=64, max_tokens=512, temperature=0.7, top_k=None, seed=0):
    """Sample N candidates, pick the argmax of the bidirectional score."""
    prompt_text = render_prompt(problem, benchmark)
    prompt_tokens = tokenizer.encode(prompt_text, prepend=tokenizer.get_bos_token_id())

    candidates = sample_candidates(
        engine, prompt_tokens,
        n=n, max_tokens=max_tokens, temperature=temperature, top_k=top_k, seed=seed,
    )
    best, scored = best_of_n(flm, rlm, tokenizer, prompt_tokens, candidates,
                             config=cfg, device=device)

    completion_text = tokenizer.decode(best.response_tokens)
    pred = extract_final_answer(completion_text, benchmark)
    correct = pred is not None and pred.strip() == (gold_answer or "").strip()
    return {
        "correct": correct,
        "pred": pred,
        "gold": gold_answer,
        "completion": completion_text,
        "log_forward": best.log_forward,
        "log_reverse": best.log_reverse,
        "num_candidates": len(candidates),
    }


# -----------------------------------------------------------------------------
def split_into_steps(text):
    """Step delimiter is `\\n\\n`, matching the FLM behavior observed in the paper."""
    return [s for s in text.split(STEP_SEP) if s.strip()]


def run_beam_search(problem, gold_answer, benchmark,
                    flm, rlm, tokenizer, engine, cfg, device,
                    k=4, n=3, max_steps=16, max_step_tokens=256,
                    temperature=0.7, top_k=None, seed=0):
    """
    Step-wise beam search (Algorithm 1 in the paper, Appendix D).

    Each active beam carries its partial response-text and the joint forward
    log-probability of the emitted steps. At each step the FLM proposes `n`
    continuations per beam, every continuation is scored with the bidirectional
    score, and the top `k` surviving beams advance. Termination fires when a
    beam emits `\\boxed{...}`.
    """
    prompt_text = render_prompt(problem, benchmark)
    prompt_tokens = tokenizer.encode(prompt_text, prepend=tokenizer.get_bos_token_id())

    # Active beams: list of (response_text_so_far, forward_logp_sum).
    active = [("", 0.0)]
    finished = []

    for step_idx in range(max_steps):
        if not active:
            break
        # Expand each active beam with n samples.
        proposals = []
        for beam_idx, (partial, forward_acc) in enumerate(active):
            beam_prompt_text = prompt_text + partial
            beam_prompt_tokens = tokenizer.encode(beam_prompt_text, prepend=tokenizer.get_bos_token_id())
            # Sample n continuations; give each its own seed for diversity.
            cont_token_lists = sample_candidates(
                engine, beam_prompt_tokens,
                n=n, max_tokens=max_step_tokens,
                temperature=temperature, top_k=top_k,
                seed=seed + 1000 * step_idx + 31 * beam_idx,
            )
            for cont_tokens in cont_token_lists:
                cont_text = tokenizer.decode(cont_tokens)
                steps = split_into_steps(cont_text)
                if not steps:
                    continue
                next_step_text = steps[0]
                # Reconstruct the response with the *just one* new step appended.
                new_partial = (partial + (STEP_SEP if partial else "") + next_step_text).strip()
                # Re-tokenize just the step we kept to get its forward log-prob.
                step_forward_logp = forward_logprob(
                    flm, tokenizer,
                    tokenizer.encode(beam_prompt_text),
                    tokenizer.encode(next_step_text),
                    device=device, length_normalize=False,
                )
                proposals.append((new_partial, forward_acc + step_forward_logp))

        if not proposals:
            break

        # Score every proposal with the bidirectional score.
        scored_proposals = []
        for (new_partial, forward_acc) in proposals:
            response_tokens = tokenizer.encode(new_partial)
            rev_logp = reverse_logprob(
                rlm, tokenizer, prompt_tokens, response_tokens,
                device=device, length_normalize=cfg.length_normalize,
            )
            fwd_logp = forward_acc / max(len(response_tokens), 1) if cfg.length_normalize else forward_acc
            bd = (1.0 - cfg.lambda_) * fwd_logp + cfg.lambda_ * rev_logp
            scored_proposals.append((bd, new_partial, forward_acc))

        scored_proposals.sort(key=lambda t: t[0], reverse=True)

        active = []
        for bd, partial, forward_acc in scored_proposals[:k]:
            if extract_boxed(partial) is not None:
                finished.append((bd, partial))
            else:
                active.append((partial, forward_acc))

        if len(finished) >= k:
            break

    # Pick the best finished beam; otherwise fall back to the best active one.
    if finished:
        finished.sort(reverse=True)
        best_text = finished[0][1]
    elif active:
        # Score active beams once more and take the top one.
        scored_active = []
        for (partial, forward_acc) in active:
            response_tokens = tokenizer.encode(partial)
            rev_logp = reverse_logprob(
                rlm, tokenizer, prompt_tokens, response_tokens,
                device=device, length_normalize=cfg.length_normalize,
            )
            fwd_logp = forward_acc / max(len(response_tokens), 1) if cfg.length_normalize else forward_acc
            bd = (1.0 - cfg.lambda_) * fwd_logp + cfg.lambda_ * rev_logp
            scored_active.append((bd, partial))
        scored_active.sort(reverse=True)
        best_text = scored_active[0][1] if scored_active else ""
    else:
        best_text = ""

    pred = extract_final_answer(best_text, benchmark)
    correct = pred is not None and pred.strip() == (gold_answer or "").strip()
    return {
        "correct": correct,
        "pred": pred,
        "gold": gold_answer,
        "completion": best_text,
    }


# -----------------------------------------------------------------------------
def load_benchmark(benchmark, max_per_task, seed=1234):
    """Return a list of (problem_text, gold_answer) tuples."""
    import datasets
    if benchmark == "gsm8k":
        ds = datasets.load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed)
        if max_per_task > 0:
            ds = ds.select(range(min(max_per_task, len(ds))))
        return [(ex["question"], re.search(r"####\s*(-?[0-9\.\,]+)", ex["answer"]).group(1).replace(",", "").strip())
                for ex in ds]
    if benchmark == "math":
        ds = datasets.load_dataset("HuggingFaceH4/MATH-500", split="test").shuffle(seed=seed)
        if max_per_task > 0:
            ds = ds.select(range(min(max_per_task, len(ds))))
        return [(ex["problem"], ex["answer"]) for ex in ds]
    raise ValueError(f"Unknown benchmark: {benchmark}. Use gsm8k or math.")


# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Reverse Reward inference with LEDOM.")
    parser.add_argument("--flm-tag", type=str, required=True, help="model tag of the forward LM")
    parser.add_argument("--rlm-tag", type=str, required=True, help="model tag of the reverse LM (LEDOM)")
    parser.add_argument("--flm-step", type=int, default=None)
    parser.add_argument("--rlm-step", type=int, default=None)
    parser.add_argument("--benchmark", type=str, default="gsm8k", choices=["gsm8k", "math"])
    parser.add_argument("--strategy", type=str, default="best_of_n", choices=["best_of_n", "beam", "greedy"])
    parser.add_argument("--n", type=int, default=64, help="BoN sample count / beam expansion count")
    parser.add_argument("--k", type=int, default=4, help="beam width")
    parser.add_argument("--lambda", dest="lambda_", type=float, default=0.4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--max-step-tokens", type=int, default=256)
    parser.add_argument("--max-per-task", type=int, default=-1, help="limit examples per benchmark (-1 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device-type", type=str, default="")
    args = parser.parse_args()

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, _, _, _, device = compute_init(device_type)

    # Load both checkpoints. FLM lives in base_checkpoints/, LEDOM in rlm_checkpoints/.
    print0("Loading FLM from base_checkpoints...")
    flm, tokenizer, _ = load_model("base", device, phase="eval", model_tag=args.flm_tag, step=args.flm_step)
    print0("Loading LEDOM from rlm_checkpoints...")
    rlm, _, _ = load_model("rlm", device, phase="eval", model_tag=args.rlm_tag, step=args.rlm_step)

    engine = Engine(flm, tokenizer)
    cfg = ReverseRewardConfig(lambda_=args.lambda_)

    # Pull the benchmark.
    examples = load_benchmark(args.benchmark, args.max_per_task, seed=1234)
    print0(f"Benchmark: {args.benchmark}   N_examples: {len(examples)}   strategy: {args.strategy}   lambda: {cfg.lambda_}")

    # Run.
    n_correct = 0
    t0 = time.time()
    for i, (problem, gold) in enumerate(examples):
        if args.strategy == "best_of_n":
            result = run_best_of_n(
                problem, gold, args.benchmark,
                flm, rlm, tokenizer, engine, cfg, device,
                n=args.n, max_tokens=args.max_tokens,
                temperature=args.temperature, top_k=args.top_k, seed=args.seed + i,
            )
        elif args.strategy == "beam":
            result = run_beam_search(
                problem, gold, args.benchmark,
                flm, rlm, tokenizer, engine, cfg, device,
                k=args.k, n=args.n, max_steps=args.max_steps,
                max_step_tokens=args.max_step_tokens,
                temperature=args.temperature, top_k=args.top_k, seed=args.seed + i,
            )
        else:  # greedy
            prompt_tokens = tokenizer.encode(render_prompt(problem, args.benchmark),
                                             prepend=tokenizer.get_bos_token_id())
            greedy = engine.generate_batch(
                prompt_tokens, num_samples=1,
                max_tokens=args.max_tokens, temperature=0.0, top_k=None, seed=args.seed + i,
            )[0][len(prompt_tokens):]
            text = tokenizer.decode(greedy)
            pred = extract_final_answer(text, args.benchmark)
            result = {
                "correct": pred is not None and pred.strip() == (gold or "").strip(),
                "pred": pred, "gold": gold, "completion": text,
            }

        n_correct += int(result["correct"])
        if i < 3 or i % 25 == 0:
            print0(f"[{i+1}/{len(examples)}] pred={result['pred']!r}  gold={result['gold']!r}  correct={result['correct']}  running_acc={n_correct/(i+1):.4f}")

    elapsed = time.time() - t0
    acc = n_correct / max(len(examples), 1)
    print0("")
    print0(f"Benchmark:    {args.benchmark}")
    print0(f"Strategy:     {args.strategy}")
    print0(f"Lambda:       {cfg.lambda_}")
    print0(f"N candidates: {args.n}")
    print0(f"Examples:     {len(examples)}")
    print0(f"Accuracy:     {acc*100:.2f}%")
    print0(f"Time:         {elapsed:.1f}s  ({elapsed/max(len(examples),1):.2f}s/example)")

    compute_cleanup()


if __name__ == "__main__":
    main()
