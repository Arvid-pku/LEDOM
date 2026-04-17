#!/bin/bash
#SBATCH -A szhoulab_h200
#SBATCH --qos=szhoulab_h200
#SBATCH -p h200-hp
#SBATCH --gres=gpu:h200:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=2-02:00:00
#SBATCH -J rlm-d34
#SBATCH -o /work/xy200/nanochat/logs/rlm-d34-%j.out
#SBATCH -e /work/xy200/nanochat/logs/rlm-d34-%j.err

# Resume LEDOM (RLM) training from step 40000 (last saved checkpoint).
# Crashed at step 44316 due to quota; re-trains ~26k more steps.
# Dataloader state at step 40000 is pq_idx=1579 (already on fresh data).
#
# Migration note: since the package was renamed nanochat -> ledom, checkpoints
# for --reverse runs now live under `rlm_checkpoints/` (not `base_checkpoints/`).
# If your step-40000 dir is still at `base_checkpoints/rlm-d34/`, move it:
#   mv $LEDOM_BASE_DIR/base_checkpoints/rlm-d34 $LEDOM_BASE_DIR/rlm_checkpoints/rlm-d34

export OMP_NUM_THREADS=1
export LEDOM_BASE_DIR=/work/xy200/nanochat

cd /hpc/group/szhoulab/yinxunjian/mycode/RLM/nanochat
source .venv/bin/activate

torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
  --reverse \
  --depth=34 \
  --model-tag=rlm-d34 \
  --device-batch-size=8 \
  --num-iterations=66079 \
  --save-every=5000 \
  --eval-every=250 \
  --sample-every=-1 \
  --run=rlm-d34 \
  --resume-from-step=40000
