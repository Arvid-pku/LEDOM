# LEDOM — `original_pretraining` branch

> This branch is an archival snapshot of the Megatron-LM-NEO training code used
> to pretrain the 2B and 7B LEDOM models reported in
> [**LEDOM: Reverse Language Model** (arXiv:2507.01335)](https://arxiv.org/abs/2507.01335).
> It is preserved **for reproducibility of the paper only**.
>
> The configuration here reflects the compute we had at the time (8 × 8 A100 80
> GB for ~2–4 weeks per model) and is **not optimized** — it's what we had to
> ship with, not what we would use today.
>
> For ongoing training, evaluation, and extension work, use the curated
> single-node implementation on the [`main`](../../tree/main) branch:
>
> ```bash
> git checkout main
> ```

## What's in this snapshot

Megatron-LM-NEO = MAP-Neo's fork of NVIDIA's
[Megatron-LM](https://github.com/NVIDIA/Megatron-LM) (see upstream attribution
further down). On top of that we layered the changes needed to train LEDOM:

| Path | What it does |
|---|---|
| `neo/` | NEO-specific entrypoint, args, and SLURM launch scripts for 2B / 7B pretraining — including `scripts/reverse_pretrain_2b.sh` and `scripts/single_reverse_pretrain_2b_multifile.sh` for the reverse factorization. |
| `reverse/` | Helpers for reverse training: `before_after.py` reverses a sample's token order with padding-aware logic; `load_reverse_tokenizer.py` sketches a reverse-token tokenizer wrapper. |
| `tools/preprocess_data.py` | Tokenize raw JSONL into mmap shards for the data loader. |
| `tools/count_mmap_token.py` | Count tokens in an mmap shard (used when composing the data mixture). |
| `megatron/` | The upstream Megatron-LM code, minimally modified to integrate wandb logging, fix a large-dataset overflow bug, and expose document-shuffle arguments for bitwise-reproducible data ordering. |

See [`neo/README.md`](neo/README.md) for the NEO-specific workflow (data
prep → mixture string → launch).

## Reverse pretraining entrypoints

- `neo/scripts/reverse_pretrain_2b.sh` — 2B LEDOM, multi-node launch.
- `neo/scripts/single_reverse_pretrain_2b_multifile.sh` — single-node debug version.

The reverse factorization is implemented by reversing token order inside the
data loader (see `reverse/before_after.py`) before feeding a standard causal
Transformer; the architecture and loss are unchanged from forward Megatron
pretraining.

## Hardware and training budget

| Scale | GPUs | Wall clock | Tokens | Final val BPB |
|---|---|---|---|---|
| LEDOM-2B | 64 × A100 80GB (8 nodes × 8) | ~307 h | 435 B | 0.63 |
| LEDOM-7B | 64 × A100 80GB (8 nodes × 8) | ~628 h | 435 B | *(preliminary, retraining underway)* |

Cluster: Oracle Cloud bare-metal nodes with 1.6 Tbit/s RDMA, TP=2, DP=32, sequence parallelism on.

## Pretrained checkpoints

- 2B (curated re-release from `main` recipe): [Corning/LEDOM-2B](https://huggingface.co/Corning/LEDOM-2B)
- 7B (preliminary, 348 B tokens): [Corning/Reverse-Model-7B-348B](https://huggingface.co/Corning/Reverse-Model-7B-348B)

## Citation

```bibtex
@article{yin2025ledom,
  title   = {LEDOM: Reverse Language Model},
  author  = {Yin, Xunjian and Cheng, Sitao and Xie, Yuxi and Hu, Xinyu and Lin, Li and Wang, Xinyi and Pan, Liangming and Wang, William Yang and Wan, Xiaojun},
  journal = {arXiv preprint arXiv:2507.01335},
  year    = {2025}
}
```

## Upstream attribution

This branch preserves — and is fully subject to the licensing of — the
[Megatron-LM-NEO](https://github.com/Arvid-pku/Megatron-LM-NEO) / [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
codebases. See [`LICENSE`](LICENSE). The NEO-side modifications (wandb
integration, overflow fixes, document-shuffle arguments, Megatron-core →
HuggingFace checkpoint conversion) come from the upstream MAP-Neo project.
