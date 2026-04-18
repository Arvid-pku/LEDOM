# LEDOM: Reverse Language Model

Reference implementation and released code for the paper

> **LEDOM: Reverse Language Model** \
> Xunjian Yin, Sitao Cheng, Yuxi Xie, Xinyu Hu, Li Lin, Xinyi Wang, Liangming Pan, William Yang Wang, Xiaojun Wan. \
> arXiv:2507.01335 — <https://arxiv.org/abs/2507.01335>

Autoregressive language models are trained exclusively left-to-right. LEDOM
explores the complementary factorization — training right-to-left at scale —
and asks what reasoning patterns emerge when a model conditions on future
context to predict the past.

We release:

1. **LEDOM**, a purely reverse autoregressive language model (2B / 7B params,
   435B tokens) pretrained with the same architecture, tokenizer, and data
   as a matched Forward Language Model (FLM) baseline.
2. **Reverse Reward**, an inference-time combination of forward likelihood
   `P(y|x)` and reverse posterior `P(x|y)` that implements noisy-channel
   verification. Reverse Reward yields up to **+6.6% on AIME 2024** and
   **+15% on AMC 2023** across DeepSeekMath / QwenMath / OpenMath2.

This repo is a minimal, hackable single-node reference implementation. The
Python package is named `ledom`. It was forked from Karpathy's
[nanochat](https://github.com/karpathy/nanochat) pretraining harness; see
[CHANGELOG.md](CHANGELOG.md) for the exact diff.

### Branches

| Branch | What's in it |
|---|---|
| [`main`](../../tree/main) *(this branch)* | Curated, single-node reference implementation of reverse pretraining and Reverse Reward. Recommended starting point. |
| [`original_pretraining`](../../tree/original_pretraining) | Megatron-LM-NEO snapshot used for the actual 2B / 7B pretraining runs in the paper. Preserved verbatim for reproducibility; the configuration reflects the compute we had at the time and is not optimized — prefer `main` for new runs. |
| [`reverse_reward`](../../tree/reverse_reward) | Original Reverse Reward inference code (Best-of-N + step-wise beam search) used to produce the math-reasoning results in the paper. Preserved verbatim for reproducibility; the `main` branch contains the cleaner reimplementation. |

## Released artifacts

| Artifact | Size | Link |
|---|---|---|
| LEDOM-2B (base) | 2B params | [Corning/LEDOM-2B](https://huggingface.co/Corning/LEDOM-2B) |
| LEDOM-7B (preliminary, 348B tokens) | 7B params | [Corning/Reverse-Model-7B-348B](https://huggingface.co/Corning/Reverse-Model-7B-348B) |
| LEDOM-2B-Math (SFT on OpenMathInstruct-2) | 2B params | *<placeholder — coming soon>* |
| FLM-2B (matched baseline) | 2B params | *<placeholder — coming soon>* |
| FLM-7B (matched baseline) | 7B params | *<placeholder — coming soon>* |
| Pretraining data mix (435B tokens) | DCLM-Baseline + MAP-Neo math/code | *<placeholder — coming soon>* |

> **Note**: the LEDOM-2B and LEDOM-7B repos are currently private. The 7B
> checkpoint above is a preliminary release (~348B training tokens) and is
> being re-trained from scratch with the same recipe used for LEDOM-2B; the
> updated checkpoint will replace it here. The remaining artifacts will be
> filled in as they are uploaded.

## Core idea

Given a text sequence `x = (x_1, ..., x_T)`:

- A **Forward Language Model (FLM)** factorizes as
  `P(x) = ∏_t P(x_t | x_1, ..., x_{t-1})`.
- **LEDOM** (Reverse Language Model, RLM) factorizes as
  `P(x) = ∏_t P(x_t | x_{t+1}, ..., x_T)`.

Both decompose the same joint distribution by the chain rule, so they share
the same theoretical optimum. The trick: reverse the token order to
`x^R = (x_T, ..., x_1)` at training time, and train a standard causal
transformer on the reversed sequence. In this repo that's a single flag:

```bash
torchrun --nproc_per_node=8 -m scripts.base_train --depth=18 --reverse
```

At inference time, the two directions encode structurally different views of
the same data, which makes them useful to combine.

## Reverse Reward (verification by inversion)

For a prompt `x` and candidate response `y`, define the **bidirectional
score**

```
log S(x, y) = (1 - λ) · log P_F(y|x) + λ · log P_R(x|y)
```

The reverse term is computed by feeding the token-reversed concatenation
`[BOS, y^R, x^R]` into LEDOM and reading per-token log-probabilities over
`x^R`. By Bayes' theorem, `log S(x,y) = log P(y|x) - λ log P(y) + const`,
i.e. **noisy-channel decoding**: the second term penalizes generic,
prompt-independent outputs.

We prove that hallucinated outputs — whose backward reconstruction degrades
relative to correct outputs with comparable forward likelihood — are
down-weighted by the bidirectional score (Proposition 1).

Reverse Reward has two inference modes:

1. **Best-of-N (response-level)**: sample N candidates from the FLM, rerank
   by `S(x, y)`, pick the argmax.
2. **Step-wise beam search**: expand each beam by `n` FLM samples per step,
   score partial responses with `S(x, y)`, keep the top `k`. Step delimiter
   is `\n\n`; termination is `\boxed{...}`.

## Quickstart

### Install

We use [`uv`](https://docs.astral.sh/uv/) for dependency management:

```bash
uv sync --extra gpu      # CUDA (A100 / H100 / ...)
uv sync --extra cpu      # CPU-only / MPS smoke test
source .venv/bin/activate
```

For development (adds pytest, matplotlib, transformers, ...):

```bash
uv sync --extra gpu --group dev
```

Checkpoints, tokenizer, and dataset shards are stored under
`$LEDOM_BASE_DIR` (default `~/.cache/ledom`).

### Train a matched FLM + LEDOM pair

The reference script trains a depth-18 FLM and LEDOM, then runs Reverse Reward
Best-of-N on GSM8K. Designed for an 8xH100 node, but the code runs on any
CUDA/MPS/CPU device.

```bash
bash runs/train_ledom.sh
```

Under the hood this does:

```bash
# 1) Tokenizer + dataset shards (same for both models).
python -m ledom.dataset -n 170
python -m scripts.tok_train

# 2) Forward LM.
torchrun --nproc_per_node=8 -m scripts.base_train -- \
    --depth=18 --model-tag=d18-flm --run=$WANDB_RUN

# 3) Reverse LM (LEDOM). Same config; --reverse flips the dataloader.
torchrun --nproc_per_node=8 -m scripts.base_train -- \
    --depth=18 --model-tag=d18-rlm --reverse --run=$WANDB_RUN

# 4) LEDOM benchmark eval (few-shot, token-reversed prompts).
python -m scripts.rlm_eval --model-tag=d18-rlm --benchmark=gsm8k

# 5) Reverse Reward Best-of-N on GSM8K.
python -m scripts.reverse_reward \
    --flm-tag=d18-flm --rlm-tag=d18-rlm \
    --benchmark=gsm8k --strategy=best_of_n \
    --n=16 --lambda=0.4 --temperature=0.7
```

### Reverse Reward on your own FLM

The inference script works with any pair of a Forward LM checkpoint and a
LEDOM checkpoint sharing the same tokenizer:

```bash
# Best-of-N on GSM8K
python -m scripts.reverse_reward \
    --flm-tag $FLM_TAG --rlm-tag $RLM_TAG \
    --benchmark gsm8k --strategy best_of_n \
    --n 64 --lambda 0.4 --temperature 0.7

# Step-wise beam search on MATH-500
python -m scripts.reverse_reward \
    --flm-tag $FLM_TAG --rlm-tag $RLM_TAG \
    --benchmark math --strategy beam \
    --k 4 --n 3 --lambda 0.4 --temperature 0.7
```

Checkpoint layout (auto-created by training):

```
$LEDOM_BASE_DIR/
├── base_checkpoints/<FLM_TAG>/      # Forward LM
└── rlm_checkpoints/<RLM_TAG>/       # LEDOM
```

## Repository layout

```
.
├── LICENSE
├── README.md
├── pyproject.toml
├── uv.lock
├── ledom/                          # library code (shared by FLM & LEDOM)
│   ├── checkpoint_manager.py
│   ├── common.py                   # compute init, dtype, logging
│   ├── dataloader.py               # BOS-bestfit packing + reverse flag
│   ├── dataset.py                  # parquet streaming + HF download
│   ├── engine.py                   # batched sampler
│   ├── flash_attention.py          # FA3 → SDPA fallback
│   ├── gpt.py                      # decoder-only Transformer
│   ├── loss_eval.py                # bits-per-byte evaluation
│   ├── optim.py                    # MuonAdamW + DistMuonAdamW
│   ├── report.py                   # markdown training report
│   ├── reverse_scoring.py          # log P_F(y|x), log P_R(x|y), bidirectional score
│   └── tokenizer.py                # RustBPE + tiktoken + HF tokenizers
├── scripts/
│   ├── base_train.py               # FLM (default) or LEDOM (--reverse)
│   ├── rlm_chat.py                 # interactive reverse generation (LEDOM CLI)
│   ├── rlm_eval.py                 # LEDOM benchmark eval (token-reversed few-shot)
│   ├── reverse_reward.py           # Best-of-N + step-wise beam search
│   └── tok_train.py                # BPE tokenizer training
└── runs/
    ├── train_ledom.sh              # end-to-end FLM + LEDOM + Reverse Reward
    ├── reverse_reward_demo.sh      # BoN + beam demo on GSM8K / MATH-500
    ├── download_data.sh            # SLURM job: download ClimbMix shards + tokenizer
    └── rlm_train.sh                # SLURM job: train/resume LEDOM on 8xH200
```

## Training details (paper configuration)

| Category | Value |
|---|---|
| Architecture | decoder-only Transformer, RoPE (base=10000), RMSNorm (ε=1e-5), SwiGLU, untied embedding/LM head, no biases, no dropout |
| 2B | 18 layers, d=2048, 8 heads, 1 KV head (MQA), FFN=16384 |
| 7B | 28 layers, d=3072, 16 heads, 16 KV heads, FFN=24576 |
| Optimizer | AdamW (β1=0.9, β2=0.95, ε=1e-8), weight decay 0.1, grad clip 1.0 |
| LR schedule | cosine, peak 2e-4 → min 2e-5, 2000-step linear warmup |
| Precision | BF16 |
| Sequence length | 8192 |
| Batching | micro 1, grad accum 32, global 1024 sequences (~8.4M tokens) |
| Hardware | 64 A100 80GB across 8 Oracle bare-metal nodes, TP=2, DP=32, SP on |
| Training time | 7B: ~628 hours. 2B: ~307 hours |
| Tokenizer | SentencePiece (vocab 32k) |

## Pretraining data

Total 435B tokens:

| Component | Source | Tokens |
|---|---|---|
| General text (`D_General`) | [DCLM-Baseline](https://arxiv.org/abs/2406.11794) (Common Crawl) | 284.16 B |
| Math (`D_Math`) | [MAP-Neo](https://arxiv.org/abs/2405.19327) (English math portion) | 102.97 B |
| Code (`D_Code`) | [MAP-Neo](https://arxiv.org/abs/2405.19327) (English code portion) | 48.24 B |

The reference script in this repo uses Karpathy's
[ClimbMix-400B](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)
shuffle (a DCLM-derived mix) so that a small-scale run works out of the box.
To reproduce the paper's data mix, point `ledom/dataset.py` at the MAP-Neo
math and code shards and combine.

## Citation

```bibtex
@article{yin2025ledom,
  title={LEDOM: Reverse Language Model},
  author={Yin, Xunjian and Cheng, Sitao and Xie, Yuxi and Hu, Xinyu and Lin, Li and Wang, Xinyi and Pan, Liangming and Wang, William Yang and Wan, Xiaojun},
  journal={arXiv preprint arXiv:2507.01335},
  year={2025}
}
```

## Acknowledgements

- This repo is a fork of [nanochat](https://github.com/karpathy/nanochat) by
  Andrej Karpathy. See [CHANGELOG.md](CHANGELOG.md) for the diff from the
  upstream commit. We re-use nanochat's decoder-only Transformer, BOS-aligned
  best-fit packing dataloader, and MuonAdamW optimizer.
- The Reverse Reward Best-of-N framing builds on
  [TRLM](https://arxiv.org/abs/2505.11772) (Chaudhary et al., 2025).
- Pretraining data: [DCLM-Baseline](https://arxiv.org/abs/2406.11794) and
  [MAP-Neo](https://arxiv.org/abs/2405.19327).
- Compute: 8 Oracle Cloud bare-metal nodes (64 A100 80GB).

## License

MIT. See [LICENSE](LICENSE).
