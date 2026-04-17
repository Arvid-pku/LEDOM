#!/bin/bash
#
# End-to-end script that trains a matched FLM + LEDOM pair, then runs the
# Reverse Reward Best-of-N benchmark on GSM8K.
#
# This script is the minimum-viable reproduction of arXiv:2507.01335 at the
# nano scale (depth-18 instead of 2B/7B). Real 2B/7B runs cost ~300/628 A100
# node-hours respectively, so the purpose of this script is to let people
# understand and exercise the LEDOM training + verification pipeline end-to-end
# in a few hours on an 8xH100 node.
#
# Usage:
#   bash runs/train_ledom.sh
#
# Set WANDB_RUN=<name> to log to wandb.

set -euo pipefail

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export LEDOM_BASE_DIR="${LEDOM_BASE_DIR:-$HOME/.cache/ledom}"
mkdir -p "$LEDOM_BASE_DIR"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

WANDB_RUN="${WANDB_RUN:-dummy}"
DEPTH="${DEPTH:-18}"
FLM_TAG="${FLM_TAG:-d${DEPTH}-flm}"
RLM_TAG="${RLM_TAG:-d${DEPTH}-rlm}"

# -----------------------------------------------------------------------------
# Data + tokenizer (identical for FLM and LEDOM).
python -m ledom.dataset -n 8
python -m ledom.dataset -n 170 &
DATA_PID=$!
python -m scripts.tok_train
echo "waiting for dataset download..."
wait $DATA_PID

# -----------------------------------------------------------------------------
# 1) Train the Forward Language Model (FLM) — standard causal LM.
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth="${DEPTH}" \
    --model-tag="${FLM_TAG}" \
    --run="${WANDB_RUN}-flm"

# 2) Train the Reverse Language Model (LEDOM) — same architecture, same data,
#    token order reversed inside the dataloader.
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth="${DEPTH}" \
    --model-tag="${RLM_TAG}" \
    --reverse \
    --core-metric-every=-1 \
    --run="${WANDB_RUN}-rlm"

# -----------------------------------------------------------------------------
# 3) Evaluate LEDOM on a reverse-factorized GSM8K benchmark (sanity check).
python -m scripts.rlm_eval \
    --model-tag "${RLM_TAG}" \
    --benchmark gsm8k \
    --num-fewshot 6 \
    --max-per-task 200 \
    --max-tokens 384

# 4) Reverse Reward Best-of-N on GSM8K using the two models together.
python -m scripts.reverse_reward \
    --flm-tag "${FLM_TAG}" \
    --rlm-tag "${RLM_TAG}" \
    --benchmark gsm8k \
    --strategy best_of_n \
    --n 16 --lambda 0.4 \
    --temperature 0.7 \
    --max-per-task 200 \
    --max-tokens 384
