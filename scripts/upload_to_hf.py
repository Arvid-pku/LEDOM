"""
Upload a LEDOM checkpoint to the Hugging Face Hub.

The script never reads or writes the HF token to disk; it pulls it from the
`HF_TOKEN` environment variable. Run as:

    HF_TOKEN=hf_xxx \
    python -m scripts.upload_to_hf \
        --repo-id Corning/LEDOM-2B \
        --checkpoint-dir /work/xy200/nanochat/base_checkpoints/rlm-d34 \
        --tokenizer-dir /work/xy200/nanochat/tokenizer \
        --step 66079 \
        --private \
        --readme release_staging/README.md

What gets uploaded:
  - model_<step>.pt   (the model weights — needs Git-LFS / Xet, handled
                       automatically by huggingface_hub)
  - meta_<step>.json  (model config + training metadata)
  - tokenizer.pkl, token_bytes.pt
  - README.md         (the model card, copied from --readme)

Optimizer shards (`optim_*.pt`) are NOT uploaded — they're only useful for
resuming training and would balloon the repo.
"""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def parse_args():
    p = argparse.ArgumentParser(description="Upload a LEDOM checkpoint to the HF Hub.")
    p.add_argument("--repo-id", required=True, help="HF repo, e.g. 'Corning/LEDOM-2B'")
    p.add_argument("--checkpoint-dir", required=True,
                   help="dir containing model_<step>.pt and meta_<step>.json")
    p.add_argument("--tokenizer-dir", required=True,
                   help="dir containing tokenizer.pkl and token_bytes.pt")
    p.add_argument("--step", type=int, required=True,
                   help="checkpoint step to publish")
    p.add_argument("--readme", required=True,
                   help="path to the model-card README.md to upload")
    p.add_argument("--private", action="store_true",
                   help="create the repo as private (default: public)")
    p.add_argument("--commit-message", type=str,
                   default="Initial LEDOM-2B release",
                   help="commit message on the Hub")
    return p.parse_args()


def main():
    args = parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("ERROR: set HF_TOKEN env var (with write scope) before running.")

    ckpt_dir = Path(args.checkpoint_dir)
    tok_dir = Path(args.tokenizer_dir)
    readme_path = Path(args.readme)

    model_path = ckpt_dir / f"model_{args.step:06d}.pt"
    meta_path = ckpt_dir / f"meta_{args.step:06d}.json"
    tok_pkl = tok_dir / "tokenizer.pkl"
    tok_bytes = tok_dir / "token_bytes.pt"

    for p in (model_path, meta_path, tok_pkl, tok_bytes, readme_path):
        if not p.exists():
            sys.exit(f"ERROR: required file missing: {p}")

    # Stage the files into a flat directory so we can do a single
    # upload_folder() call with a clean repo layout.
    staging = Path(tempfile.mkdtemp(prefix="ledom_upload_"))
    print(f"Staging files into {staging}")
    try:
        for src in (model_path, meta_path, tok_pkl, tok_bytes):
            shutil.copy(src, staging / src.name)
        shutil.copy(readme_path, staging / "README.md")

        # Create the repo if it doesn't already exist (idempotent).
        api = HfApi(token=token)
        create_repo(
            repo_id=args.repo_id,
            repo_type="model",
            private=args.private,
            exist_ok=True,
            token=token,
        )
        print(f"Repo ready: https://huggingface.co/{args.repo_id} (private={args.private})")

        # Upload everything in one shot. huggingface_hub will route the large
        # .pt file through Xet / LFS automatically.
        commit = api.upload_folder(
            repo_id=args.repo_id,
            folder_path=str(staging),
            repo_type="model",
            commit_message=args.commit_message,
            token=token,
        )
        print("Upload finished. Commit URL:")
        print(f"  {commit.commit_url}")
        print(f"Model page:")
        print(f"  https://huggingface.co/{args.repo_id}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
