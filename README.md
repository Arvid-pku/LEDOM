> ⚠️ **You are on the `reverse_reward` branch of the LEDOM repo.**
>
> This branch is an unmodified snapshot of the **original Reverse Reward
> inference code** used to produce the math-reasoning results in
> [the paper (arXiv:2507.01335)](https://arxiv.org/abs/2507.01335).
> It is preserved here for reproducibility only.
>
> For ongoing use we recommend the `main` branch, which contains a cleaner,
> single-node reimplementation of Reverse Reward (Best-of-N reranking and
> step-wise beam search) with the same math semantics.
>
> ```bash
> git checkout main
> ```
>
> ---

# Reverse Reward

Inference code for the **verification-by-inversion** application of LEDOM
(arXiv:2507.01335, §5): combine the forward-LM likelihood `P(y|x)` with the
LEDOM posterior `P(x|y)` to rerank candidate solutions from a strong forward
model.

The bidirectional score (paper Eq. 7) is

```
log S(x, y) = (1 - λ) · log P_F(y | x) + λ · log P_R(x | y)
```

and we instantiate two decoding strategies on top of it:

- **Response-level Best-of-N reranking** — sample `N` candidates from the FLM,
  score each with `S(x, y)`, pick the argmax.
- **Step-wise beam search** — split responses at `\n\n`, expand each active
  beam by `n` FLM samples per step, score partial responses with `S(x, y)`,
  keep the top `k`. Terminate on `\boxed{...}`.

See paper §5 and Algorithm 1 for the formal description.

## Layout

```
.
├── README.md                       # this file
├── LICENSE
├── inference_vllm_trlm.py          # Best-of-N with forward + reverse scoring (main script)
├── inference_vllm_gsm8k.py         # Best-of-N on GSM8K (dataset-specific variant)
└── beam_search/                    # step-wise beam search
    ├── beam_search.py              #   BeamSearchScorer class
    ├── inference.py                #   main step-wise driver (MATH/GSM8K/AIME/AMC)
    ├── postprocess.py              #   majority-voted accuracy from a results jsonl
    ├── reverse_inference.sh        #   launcher for reverse-reward beam search
    └── utils/
        ├── __init__.py             #   I/O + loading helpers
        └── math_eval.py            #   MATH answer extraction + equality check
```

## Dependencies

The scripts expect a recent PyTorch + CUDA stack plus:

- `transformers`
- `vllm`
- `datasets`
- `huggingface_hub`
- `jsonlines`
- `tqdm`, `pandas`, `numpy`

We ran this with `vllm==0.6.x` and `transformers==4.45` on A100-80 GB and H100
nodes.

## Running Best-of-N (response-level)

`inference_vllm_trlm.py` is the reference Best-of-N script. It samples from a
forward model (Qwen-Math / OpenMath2 / Llama-3.1 / DeepSeek-Math) and scores
each candidate with an RLM (LEDOM or a math-SFTed LEDOM variant) using the
bidirectional score.

Edit the top of the script to pick the forward model, reverse model, and
benchmark (`MATH`, `gsm8k`, `aime24`, `amc23`, `alpaca`):

```python
forward_model = "OpenMath2"       # see the switchboard at the top
reverse_model = "math_rlm_hard"   # see the switchboard at the top
dataset       = "MATH"
```

Then:

```bash
python inference_vllm_trlm.py
```

Defaults: `N=16`, temperature 0.7, max 1024 new tokens per candidate. λ is
baked into the scoring function as the exponent on the reverse term; see the
code.

## Running step-wise beam search

```bash
cd beam_search
bash reverse_inference.sh <gpu_ids> <output_filename.jsonl>
# example:
#   bash reverse_inference.sh 0,1 reverse_beam_N64.jsonl
```

Key flags (see `inference.py` for the full list):

- `--reverse` enables Reverse Reward scoring (drop it to get plain FLM
  beam search as a sanity baseline).
- `--beam_size`, `--rollout_num_sequences`, `--temperature`.
- `--alpha`, `--beta` control the forward/reverse mixing weights.
- `--data_name` picks the benchmark loader: `math`, `gsm8k`, `aime24`,
  `amc23`, `openmath`.
- `--forward_model_path`, `--reverse_model_path` point at local checkpoint
  dirs or Hugging Face repo ids.

### Accuracy

```bash
python postprocess.py outputs/reverse_beam_N64.jsonl
```

## Pretrained reverse models

- [Corning/Reverse-Model-7B-348B](https://huggingface.co/Corning/Reverse-Model-7B-348B)
  — the 7B LEDOM used for most of the paper's math experiments.
  (A re-trained version with the `main`-branch recipe will supersede this;
  see the `main` branch's README for the current released artifacts.)

## Citation

```bibtex
@article{yin2025ledom,
  title   = {LEDOM: Reverse Language Model},
  author  = {Yin, Xunjian and Cheng, Sitao and Xie, Yuxi and Hu, Xinyu and Lin, Li and Wang, Xinyi and Pan, Liangming and Wang, William Yang and Wan, Xiaojun},
  journal = {arXiv preprint arXiv:2507.01335},
  year    = {2025}
}
```
