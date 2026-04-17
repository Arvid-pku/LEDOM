#!/bin/bash
#SBATCH -A szhoulab
#SBATCH -p common
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH -J download-data
#SBATCH -o /work/xy200/nanochat/logs/download-data-%j.out
#SBATCH -e /work/xy200/nanochat/logs/download-data-%j.err

# Download ClimbMix-400B dataset shards and train tokenizer.
# For d34 ratio=40, we need ~1500 shards (~150GB on disk).
# Each shard is ~100MB, download takes a while.

export LEDOM_BASE_DIR=/work/xy200/nanochat
mkdir -p "$LEDOM_BASE_DIR"

cd /hpc/group/szhoulab/yinxunjian/mycode/RLM/nanochat
source .venv/bin/activate

# Step 1: download a small batch first for tokenizer training (~8 shards).
python -m ledom.dataset -n 8 -w 4
# Step 2: train the BPE tokenizer on the first 8 shards.
python -m scripts.tok_train
# Step 3: download remaining shards (1500 total for d34 ratio=40).
python -m ledom.dataset -n 1500 -w 4

echo "Data download and tokenizer training complete."
echo "Total shards downloaded:"
ls "$LEDOM_BASE_DIR"/base_data_climbmix/*.parquet | wc -l
