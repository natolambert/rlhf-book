# Reward Model Training

![Overview of the RLHF training loop.](../../book/images/rlhf-overview.png)

Educational implementations of reward model training for [RLHF Book](https://rlhfbook.com).
See **Chapter 5: Reward Models** for mathematical derivations and intuitions.

> **⚠️ IN DEVELOPMENT**: These implementations are experimental. All three reward models now include config-driven training with validation logging, but datasets and evaluation still need refinement. Contributions welcome!

## Algorithms

| Algorithm | Script | Key Idea |
|-----------|--------|----------|
| **ORM** | `train_orm.py` | Outcome Reward Model - scores full responses |
| **Preference RM** | `train_preference_rm.py` | Bradley-Terry model for pairwise preferences |
| **PRM** | `train_prm.py` | Process Reward Model - scores intermediate steps |

## Reference Runs

| Algorithm | wandb | Status |
|-----------|-------|--------|
| **ORM** | [run](https://wandb.ai/rlhf-book/core/runs/3gkoqb7f) | Experimental |
| **Preference RM** | [run](https://wandb.ai/rlhf-book/core/runs/1g3y9bcc) | Experimental |
| **PRM** | [run](https://wandb.ai/rlhf-book/core/runs/iv4d966d) | Experimental |

## Quick Start

```bash
cd code/
uv sync

# Train ORM
WANDB_PROJECT=rlhf-book uv run python -m reward_models.train_orm \
    --config reward_models/configs/orm.yaml

# Train Preference RM (Bradley-Terry)
WANDB_PROJECT=rlhf-book uv run python -m reward_models.train_preference_rm \
    --config reward_models/configs/preference_rm.yaml

# Train PRM
WANDB_PROJECT=rlhf-book uv run python -m reward_models.train_prm \
    --config reward_models/configs/prm.yaml
```

## Reward Model Configuration

The ORM, PRM, and Preference RM scripts use `reward_models/configs/orm.yaml`,
`reward_models/configs/prm.yaml`, and `reward_models/configs/preference_rm.yaml`,
respectively. For smaller runs, copy the YAML file and edit the copy.

The default config trains Qwen3-0.6B on 5k UltraFeedback preference pairs with:

- effective batch size 16
- learning rate 5e-5
- 2 epochs
- 10% validation split
- linear warmup + linear decay
- validation logging every 25 optimizer steps

These defaults were selected from a small sweep and are intended as a cleaner
educational baseline, not universally optimal hyperparameters.

Reward models are commonly trained for around one epoch to reduce overfitting. This example uses two epochs because it produced cleaner validation curves in a small local 5k-pair sweep, but users should monitor `val/loss` and `val/accuracy` during the second epoch and reduce `epochs` if validation metrics degrade.

## Evaluate on RewardBench

`eval_rewardbench.py` scores a trained preference RM on [RewardBench](https://arxiv.org/abs/2403.13787), with the
official sections and weights. Set `save_model: true` in `configs/preference_rm.yaml`, train, then run:

```bash
uv run python -m reward_models.eval_rewardbench --model_path outputs/preference_rm
```

One run of the default config:

| Section | Model | Longer wins |
|---------|-------|-------------|
| Chat | 91.3% | 77.8% |
| Chat Hard | 38.2% | 30.0% |
| Safety | 45.1% | 39.9% |
| Reasoning | 69.2% | 32.6% |
| **Overall** | **60.9%** | **45.1%** |

"Longer wins" always picks the longer answer, without any model. Read each score against it: 91% on Chat looks
strong, but length alone gets 78%. Over all pairs, this model is right 78.5% of the time when the better answer is
longer, and 46.3% when it is shorter.

Runs differ by a few points: four runs of this config scored 58% to 62% overall. The evaluation takes about
3 minutes on an A10.

## Known Issues

- Training curves may be noisy - hyperparameters not yet optimized
- Dataset selection and preprocessing may need refinement
- Model architectures are simplified for educational purposes

## TODOs for Community Contributions

- [ ] Add data augmentation and curriculum learning
