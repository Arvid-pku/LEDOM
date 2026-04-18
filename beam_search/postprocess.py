"""Compute majority-voted accuracy from a beam-search results jsonl."""
import argparse

from utils import majority_voting, jsonlines_load, math_equal


def main():
    parser = argparse.ArgumentParser(description="Majority-voted accuracy on MATH-500 results.")
    parser.add_argument("results_file", help="Path to a beam-search results .jsonl")
    parser.add_argument("--total", type=int, default=500, help="Full test-set size (MATH-500 default)")
    args = parser.parse_args()

    results = jsonlines_load(args.results_file)
    is_correct = []
    for rst in results:
        pred = majority_voting(rst["predictions"])
        is_correct.append(math_equal(pred, rst["answer"]))
    print("accuracy: {accuracy:.2f}% ({num}/{total} samples)".format(
        accuracy=sum(is_correct) / max(1, len(is_correct)) * 100,
        num=len(is_correct),
        total=args.total,
    ))


if __name__ == "__main__":
    main()
