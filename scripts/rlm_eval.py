"""
Benchmark evaluation for LEDOM (arXiv:2507.01335, Section 4).

Key idea (paper Section 4, Eq. (10)):
  For a standard task instance with question Q, steps S, and answer A, the
  LEDOM input is

      Q1^R :Question
      S1^R :Step
      A1^R :Answer
      ...
      Q_test^R :Question

  where `x^R` denotes token-level reversal. The textual markers
  `Question`, `Step`, `Answer` are fixed strings and are NOT reversed. The
  model generates `S_test^R :Step` and `A_test^R :Answer`, which are then
  un-reversed to obtain the predicted answer.

Supported benchmark: GSM8K (the default few-shot math reasoning benchmark used
in the paper). Add your own via the `build_examples` hook below.

Example:
    python -m scripts.rlm_eval --model-tag d18-rlm --benchmark gsm8k \\
        --num-fewshot 6 --max-per-task 200
"""

import argparse
import os
import re
import time

import torch

from ledom.common import compute_init, compute_cleanup, print0, autodetect_device_type
from ledom.checkpoint_manager import load_model
from ledom.engine import Engine


# -----------------------------------------------------------------------------
# Token-reversal helpers. Note: token reversal ≠ character/string reversal.
# We reverse the *token ids* between the fixed markers so that the reverse
# substring matches the distribution the RLM saw at training time.

def reverse_tokens(tokenizer, text):
    """Encode `text`, reverse the token list, decode back to a string."""
    ids = tokenizer.encode(text)
    if not ids:
        return text
    return tokenizer.decode(list(reversed(ids)))


def build_fewshot_prompt(tokenizer, demos, question):
    """
    Build the LEDOM few-shot prompt exactly as described in paper Eq. (10).

    demos: list of dicts with keys {question, steps, answer}
    question: the test question string
    """
    chunks = []
    for d in demos:
        qr = reverse_tokens(tokenizer, d["question"])
        sr = reverse_tokens(tokenizer, d["steps"])
        ar = reverse_tokens(tokenizer, d["answer"])
        chunks.append(
            f"{qr} :Question\n{sr} :Step\n{ar} :Answer\n"
        )
    # Test question appears last, only the Question marker is present.
    qr = reverse_tokens(tokenizer, question)
    chunks.append(f"{qr} :Question\n")
    return "".join(chunks)


def decode_lm_output(tokenizer, generated_ids):
    """
    The RLM output comes out token-reversed. Reverse it back so it reads
    naturally, then return.
    """
    return tokenizer.decode(list(reversed(generated_ids)))


# -----------------------------------------------------------------------------
GSM_ANSWER_RE = re.compile(r"####\s*(-?[0-9\.\,]+)")


def parse_gsm8k_row(row):
    """
    Separate GSM8K's `answer` field into step-chain and final numeric answer.
    """
    ans = row["answer"]
    match = GSM_ANSWER_RE.search(ans)
    if match:
        final = match.group(1).replace(",", "").strip()
        steps = ans[:match.start()].strip()
    else:
        final, steps = "", ans.strip()
    return {
        "question": row["question"].strip(),
        "steps": steps,
        "answer": final,
    }


def build_examples(benchmark, num_fewshot, max_examples, seed=1234):
    """
    Return (demos, tests) where each is a list of dicts with keys
    {question, steps, answer}. `demos` is shared across all test queries.
    """
    import datasets
    if benchmark != "gsm8k":
        raise NotImplementedError(f"Only gsm8k is wired up today. Got {benchmark!r}.")

    train = datasets.load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed)
    test = datasets.load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed)
    if max_examples > 0:
        test = test.select(range(min(max_examples, len(test))))

    demos = [parse_gsm8k_row(train[i]) for i in range(num_fewshot)]
    tests = [parse_gsm8k_row(row) for row in test]
    return demos, tests


# -----------------------------------------------------------------------------
def extract_final_answer_from_forward_text(text, benchmark):
    if benchmark == "gsm8k":
        m = GSM_ANSWER_RE.search(text)
        if m:
            return m.group(1).replace(",", "").strip()
    return None


# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="LEDOM benchmark evaluation with token-reversed prompts.")
    parser.add_argument("--model-tag", type=str, required=True, help="LEDOM model tag (rlm_checkpoints/<tag>)")
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--benchmark", type=str, default="gsm8k", choices=["gsm8k"])
    parser.add_argument("--num-fewshot", type=int, default=6)
    parser.add_argument("--max-per-task", type=int, default=-1)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device-type", type=str, default="")
    args = parser.parse_args()

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    _, _, _, _, device = compute_init(device_type)

    print0(f"Loading LEDOM from rlm_checkpoints: tag={args.model_tag}")
    rlm, tokenizer, meta = load_model("rlm", device, phase="eval", model_tag=args.model_tag, step=args.step)

    if not meta.get("user_config", {}).get("reverse", False):
        print0("!" * 80)
        print0("WARNING: this checkpoint was trained WITHOUT --reverse. Few-shot token-reversed")
        print0("         prompting expects a reverse-trained model. Results may be garbage.")
        print0("!" * 80)

    engine = Engine(rlm, tokenizer)
    demos, tests = build_examples(args.benchmark, args.num_fewshot, args.max_per_task)
    print0(f"Benchmark {args.benchmark}: {len(tests)} test examples, {len(demos)} few-shot demos")

    n_correct = 0
    t0 = time.time()
    for i, ex in enumerate(tests):
        prompt_str = build_fewshot_prompt(tokenizer, demos, ex["question"])
        prompt_tokens = tokenizer.encode(prompt_str, prepend=tokenizer.get_bos_token_id())

        outputs = engine.generate_batch(
            prompt_tokens, num_samples=1,
            max_tokens=args.max_tokens, temperature=args.temperature, seed=i,
        )
        new_tokens = outputs[0][len(prompt_tokens):]
        # The RLM's output is still in reversed-token space. Reverse it back to
        # human-readable form before answer extraction.
        forward_text = decode_lm_output(tokenizer, new_tokens)

        pred = extract_final_answer_from_forward_text(forward_text, args.benchmark)
        correct = pred is not None and pred == ex["answer"]
        n_correct += int(correct)

        if i < 3 or i % 25 == 0:
            acc = n_correct / (i + 1)
            print0(f"[{i+1}/{len(tests)}] pred={pred!r} gold={ex['answer']!r} correct={correct} running_acc={acc:.4f}")

    acc = n_correct / max(len(tests), 1)
    elapsed = time.time() - t0
    print0("")
    print0(f"Benchmark: {args.benchmark}")
    print0(f"num_fewshot: {args.num_fewshot}")
    print0(f"Examples: {len(tests)}")
    print0(f"Accuracy: {acc*100:.2f}%")
    print0(f"Time: {elapsed:.1f}s  ({elapsed/max(len(tests),1):.2f}s/example)")

    compute_cleanup()


if __name__ == "__main__":
    main()
