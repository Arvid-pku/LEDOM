#!/usr/bin/env bash
# Run Reverse-Reward step-wise beam search on MATH-500.
# Usage: bash reverse_inference.sh <gpu_ids>  <output_filename>
# Example:   bash reverse_inference.sh 0,1 reverse_beam_N64.jsonl

set -eu -x

export CUDA_VISIBLE_DEVICES=${1:?specify GPU ids, e.g. 0,1}
FILENAME=${2:?specify an output .jsonl filename}
OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"

mkdir -p "${OUTPUT_DIR}"

python -X importtime inference.py \
    --out_filename "${OUTPUT_DIR}/${FILENAME}" \
    --seed 0 \
    --bf16 \
    --reverse \
    --sampling \
    --no_normalize \
    --data_name math \
    --beam_size 32 \
    --rollout_num_sequences 64 \
    --temperature 0.7 \
    --repetition_penalty 1.0 \
    --alpha 1.0 \
    --beta 1.0 \
    --max_num_steps 1 \
    --max_length 1024
