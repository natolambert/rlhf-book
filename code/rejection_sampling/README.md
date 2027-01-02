# Rejection Sampling

![Rejection sampling overview.](../../book/images/rejection-sampling.png)

Educational implementation of rejection sampling (RS) for RLHF, accompanying
Chapter 9 of [the RLHF Book](https://rlhfbook.com). See the parent
[`code/README.md`](../README.md) for installation, configuration, and memory
requirements. The pipeline:

1. Generate `N` rollouts per GSM8K training prompt with `Qwen/Qwen3-1.7B`.
2. Score every rollout with a reward model (`nvidia/AceMath-7B-RM` by default;
   see [Swapping the reward model](#swapping-the-reward-model)).
3. Select a subset of (prompt, completion) pairs via one of four selection configs.
4. SFT `Qwen/Qwen3-1.7B` on the selected subset.
5. Evaluate exact-match accuracy on the GSM8K test split.

The two chapter selection strategies are each paired with a matched
random-selection baseline at the same sample budget. Comparing
`top_per_prompt` against `random_per_prompt` (and `top_k_overall` against
`random_k_overall`) isolates whether the reward model actually knows which
completion is good: each pair produces the same number of training pairs with
the same structural shape, so the only difference is whether selection uses
the reward or a coin flip.

## Selection strategies

| Strategy            | Config                           | What it keeps                                                               | Intuition |
|---------------------|----------------------------------|-----------------------------------------------------------------------------|-----------|
| `top_per_prompt`    | `configs/top_per_prompt.yaml`    | Argmax-reward completion per prompt (M pairs).                              | Classic RS: one chosen completion per question, covering every prompt in the train set. |
| `random_per_prompt` | `configs/random_per_prompt.yaml` | One completion per prompt picked uniformly at random (M pairs). Seeded by `cfg.seed`. | Fair control for `top_per_prompt`: same dataset size, same prompt coverage, but ignores the reward model. |
| `top_k_overall`     | `configs/top_k_overall.yaml`     | Top-K completions across the full M × N matrix (K pairs).                   | Lets the reward model concentrate training data on the easiest-to-score prompts. Can pick multiple completions from the same prompt. |
| `random_k_overall`  | `configs/random_k_overall.yaml`  | K pairs sampled uniformly at random from the flat M × N pool. Same `top_k` as `top_k_overall`. Seeded by `cfg.seed`. | Fair control for `top_k_overall`: same sample budget, same flat structure, but ignores the reward model. |

All four YAMLs share identical generation/scoring parameters so the Stage 1/2
cache is shared across strategies — only the selection step differs.

## Reference Runs

| Strategy | wandb | Status |
|----------|-------|--------|
| **top_per_prompt** | [rs_top_per_prompt_gsm8k](https://wandb.ai/rlhf-book/core/runs/ohm3xnga) | ✅ Completed |
| **random_per_prompt** | [rs_random_per_prompt_gsm8k](https://wandb.ai/rlhf-book/core/runs/y3pbcla7) | ✅ Completed |
| **top_k_overall** | [rs_top_k_overall_gsm8k](https://wandb.ai/rlhf-book/core/runs/w75hklzs) | ✅ Completed |
| **random_k_overall** | [rs_random_k_overall_gsm8k](https://wandb.ai/rlhf-book/core/runs/egeyr1q3) | ✅ Completed |

![Rejection sampling accuracy curves across the four reference runs](../images/wandb_rejection_sampling.png)

On the 1k-train / 200-test GSM8K slice used for this repo, `top_k_overall`
beat its matched random baseline, while `top_per_prompt` and
`random_per_prompt` were effectively tied. Treat those small gaps as slice
noise rather than a stable ordering.

## Quick start

```bash
cd code/

# The config logs to the rlhf-book W&B project by default. Override or disable it:
# export WANDB_PROJECT=<your-wandb-project>
# export WANDB_MODE=disabled

# (1) Sanity check: run the worked selection example from Chapter 9.
uv run python -m rejection_sampling.selection

# (2) Run preprocess alone (Stage 1 + Stage 2). Produces one JSONL cache file.
uv run python -m rejection_sampling.preprocess \
    --config rejection_sampling/configs/top_per_prompt.yaml

# (3) Train + eval for each strategy. train.py auto-runs preprocess on the
# first call and then hits the cache on subsequent calls.
uv run python -m rejection_sampling.train \
    --config rejection_sampling/configs/top_per_prompt.yaml
uv run python -m rejection_sampling.train \
    --config rejection_sampling/configs/random_per_prompt.yaml
uv run python -m rejection_sampling.train \
    --config rejection_sampling/configs/top_k_overall.yaml
uv run python -m rejection_sampling.train \
    --config rejection_sampling/configs/random_k_overall.yaml
```

When W&B logging is enabled, the four runs land in your project as separate runs, each logging a
`test_accuracy` scalar you can compare in the dashboard. Pair each selection
method with its matched random baseline when reading the results.

## Swapping the reward model

AceMath-7B-RM is trained on math solutions, so it is close to a verifier for
GSM8K. A general preference reward model, trained on chat preferences like
UltraFeedback, is the more common case in RLHF, and it is an open question
whether it still picks correct answers. Two config fields choose the scorer:

| `reward_model_type` | `reward_model_name` | Loaded with |
|---------------------|---------------------|-------------|
| `sequence_classification` (default) | A Hub id, e.g. `nvidia/AceMath-7B-RM` or `Skywork/Skywork-Reward-V2-Qwen3-0.6B` | `AutoModelForSequenceClassification`, one output, left padding |
| `rlhf_book_preference` | A directory written by `reward_models.train_preference_rm` with `save_model: true` | `PreferenceRewardModel.load`, right padding, same tokenization as training |

`reward_use_system_prompt` (default `true`) keeps AceMath's "reason step by
step" system prompt in the scoring chat. Set it to `false` for a reward model
trained on plain user/assistant turns, such as the book's own.

Ready-made configs:

```bash
# A general off-the-shelf preference RM
uv run python -m rejection_sampling.train \
    --config rejection_sampling/configs/top_per_prompt_skywork.yaml

# The Chapter 5 Bradley-Terry RM: train and save it first
# (set save_model: true in reward_models/configs/preference_rm.yaml)
uv run python -m reward_models.train_preference_rm \
    --config reward_models/configs/preference_rm.yaml
uv run python -m rejection_sampling.train \
    --config rejection_sampling/configs/top_per_prompt_book_rm.yaml
```

Compare each against the existing `random_*` config with the same shape. The
rollouts are shared, so the random baseline is the same one the AceMath runs
use. Before paying for SFT, run `rejection_sampling.diagnostics` on each
scored cache: the per-row winrate and best-of-N sweep show directly whether
the reward model separates correct from incorrect completions:

```bash
# preprocess prints the cache path as "Wrote rollout cache: ..."
uv run --extra diagnostics python -m rejection_sampling.diagnostics \
    --cache rejection_sampling/output/rollouts/<hash>.jsonl
```

One comparison on the default 1k-prompt slice (Qwen3-1.7B, 8 completions per
prompt, seed 42, one run each). 84.7% of the 8,000 completions were correct,
so only the 250 prompts with a mix of right and wrong answers can tell the
reward models apart:

| Reward model | argmax(reward) correct on mixed prompts | Gap over random (61.2%) | 95% bootstrap CI |
|---|---|---|---|
| `nvidia/AceMath-7B-RM` | 92.4% | +31.2 pts | +27.4 to +34.8 |
| `Skywork/Skywork-Reward-V2-Qwen3-0.6B` | 80.0% | +18.8 pts | +14.3 to +23.2 |
| Book RM (Qwen3-0.6B-Base, 5k UltraFeedback pairs) | 67.6% | +6.4 pts | +1.1 to +11.7 |

For scale, always picking the shortest completion is correct on 59.2% of these
prompts and the longest on 51.6% (by character count).

Both general preference RMs pick correct answers more often than chance, and
AceMath does best. This does not isolate math training as the reason: AceMath
has 7B parameters and the other two have 0.6B. Treat the book RM's small gain
with care: it was trained once, and on RewardBench it scores 60.4% overall
(Reasoning 62.7%).

## Cache mechanics

Stage 1 (rollouts) and Stage 2 (scoring) are expensive; selection is cheap.
Every training run hashes the generation/scoring parameters into a short
cache key and writes the result to:

    rejection_sampling/output/rollouts/<hash>.jsonl

Each line is one prompt's scored rollouts:

```json
{"question": "...", "answer": "72", "completions": ["...", "..."], "rewards": [0.71, 0.33, ...]}
```

If the cache file for the current config already exists, `preprocess.run()`
and `train.py` skip Stages 1 and 2 entirely. To force a re-run, delete the
hash file (or change any of: reward model, policy model, dataset slice,
sampling params, seed, `num_completions_per_prompt`, `max_new_tokens`). For
`rlhf_book_preference`, the key also covers the saved `reward_head.pt`, so
retraining the reward model into the same folder triggers a fresh scoring pass.

Stage 1 also writes `rollouts/<rollout_hash>.rollouts.jsonl` (completions,
no rewards), keyed on the generation settings only. It is kept after scoring,
so a config that changes only the reward model reuses the same completions
and reruns Stage 2 alone.

The `rejection_sampling/output/` directory is gitignored.

## Wandb

The module reads `WANDB_ENTITY`, `WANDB_PROJECT`, `WANDB_RUN_NAME`, and
`WANDB_API_KEY` from the environment. The YAML configs set
`wandb_project: rlhf-book` by default and intentionally do not set an entity,
so runs land in your default W&B account or team. Official maintainers can set
`WANDB_ENTITY=rlhf-book WANDB_PROJECT=core` to publish reference runs. To
disable logging, set `WANDB_MODE=disabled`, or set `wandb_project: null` in the
YAML and leave `WANDB_PROJECT` unset.
