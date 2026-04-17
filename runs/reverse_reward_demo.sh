#!/bin/bash
#
# Minimal demo of Reverse Reward on GSM8K and MATH-500 with an already-trained
# FLM + LEDOM pair. Assumes `runs/train_ledom.sh` (or equivalent) has produced
# checkpoints under `$LEDOM_BASE_DIR/base_checkpoints/<FLM_TAG>` and
# `$LEDOM_BASE_DIR/rlm_checkpoints/<RLM_TAG>`.
#
# Usage: bash runs/reverse_reward_demo.sh

set -euo pipefail

export LEDOM_BASE_DIR="${LEDOM_BASE_DIR:-$HOME/.cache/ledom}"

FLM_TAG="${FLM_TAG:-d18-flm}"
RLM_TAG="${RLM_TAG:-d18-rlm}"

# Best-of-N on GSM8K (lambda=0.4 is a good default; try 0.3..0.5).
python -m scripts.reverse_reward \
    --flm-tag "${FLM_TAG}" --rlm-tag "${RLM_TAG}" \
    --benchmark gsm8k --strategy best_of_n \
    --n 32 --lambda 0.4 --temperature 0.7 \
    --max-per-task 100

# Step-wise beam search on MATH-500 (k=4 beams, n=3 expansions per step).
python -m scripts.reverse_reward \
    --flm-tag "${FLM_TAG}" --rlm-tag "${RLM_TAG}" \
    --benchmark math --strategy beam \
    --k 4 --n 3 --lambda 0.4 --temperature 0.7 \
    --max-steps 16 --max-step-tokens 256 \
    --max-per-task 100
