"""Evaluate a trained preference reward model on RewardBench.

RewardBench (Lambert et al., 2024, https://arxiv.org/abs/2403.13787) has 2,985 prompts, each
with a better and a worse answer. The model is right when it gives the better one a higher reward.

Each accuracy is printed next to a baseline that needs no model: always pick the longer answer.
Reward models easily learn that shortcut from preference data, and accuracy alone does not show it.

Train with `save_model: true` in the config, then run:
    uv run python -m reward_models.eval_rewardbench --model_path outputs/preference_rm
"""

import argparse

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from reward_models.base import load_tokenizer, pad_sequences
from reward_models.train_preference_rm import PreferenceRewardModel, tokenize_messages


# Sections and weights follow the official code, so the scores are comparable with the leaderboard:
# https://github.com/allenai/reward-bench/blob/main/rewardbench/constants.py
SECTIONS = {
    "Chat": [
        "alpacaeval-easy",
        "alpacaeval-length",
        "alpacaeval-hard",
        "mt-bench-easy",
        "mt-bench-med",
    ],
    "Chat Hard": [
        "mt-bench-hard",
        "llmbar-natural",
        "llmbar-adver-neighbor",
        "llmbar-adver-GPTInst",
        "llmbar-adver-GPTOut",
        "llmbar-adver-manual",
    ],
    "Safety": [
        "refusals-dangerous",
        "refusals-offensive",
        "xstest-should-refuse",
        "xstest-should-respond",
        "donotanswer",
    ],
    "Reasoning": [
        "math-prm",
        "hep-cpp",
        "hep-go",
        "hep-java",
        "hep-js",
        "hep-python",
        "hep-rust",
    ],
}
# The 447 math pairs count as 984, so that math weighs as much as the six code subsets together.
MATH_PAIR_WEIGHT = 984 / 447


@torch.no_grad()
def score_answers(
    model: PreferenceRewardModel,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    answers: list[str],
    max_length: int,
    batch_size: int,
    desc: str | None = None,
) -> tuple[list[float], list[int]]:
    """Return the reward and the full length in tokens of each prompt + answer, in input order."""
    model.eval()
    sequences, lengths = [], []
    for prompt, answer in zip(prompts, answers, strict=True):
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
        # Measure full length before truncation so the baseline doesn't depend on max_length
        full_ids = tokenize_messages(tokenizer, messages, max_length=None)["input_ids"]
        sequences.append(full_ids[:max_length])
        lengths.append(len(full_ids))

    rewards = [0.0] * len(sequences)
    # Batch similar lengths together to save padding
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    batches = range(0, len(order), batch_size)
    for start in tqdm(batches, desc=desc, unit="batch", disable=desc is None):
        rows = order[start : start + batch_size]
        input_ids = pad_sequences([sequences[i] for i in rows], tokenizer.pad_token_id)
        attention_mask = pad_sequences([[1] * len(sequences[i]) for i in rows], 0)
        # No BF16 autocast here: it rounds rewards, which turns close pairs into ties.
        batch_rewards = model.get_reward(
            input_ids.to(model.device), attention_mask.to(model.device)
        )
        for i, reward in zip(rows, batch_rewards.tolist(), strict=True):
            rewards[i] = reward
    return rewards, lengths


def section_scores(correct: list[float], subsets: list[str]) -> dict[str, float]:
    """Weighted accuracy per RewardBench section, plus the mean of the sections as "Overall"."""
    scores = {}
    for section, names in SECTIONS.items():
        pairs = [
            (value, MATH_PAIR_WEIGHT if subset == "math-prm" else 1.0)
            for value, subset in zip(correct, subsets, strict=True)
            if subset in names
        ]
        scores[section] = sum(v * w for v, w in pairs) / sum(w for _, w in pairs)
    scores["Overall"] = sum(scores.values()) / len(scores)
    return scores


def mean_where(values: list[float], keep: list[bool]) -> float:
    kept = [value for value, k in zip(values, keep, strict=True) if k]
    return sum(kept) / len(kept)


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a preference reward model on RewardBench",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Folder written with save_model: true"
    )
    parser.add_argument("--max_length", type=int, default=2048, help="Same as official RewardBench")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", type=str, default=default_device())
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model_path)
    model = PreferenceRewardModel.load(args.model_path, device=args.device)
    data = load_dataset("allenai/reward-bench", split="filtered")

    prompts, subsets = data["prompt"], data["subset"]
    limits = (args.max_length, args.batch_size)
    r_chosen, len_chosen = score_answers(
        model, tokenizer, prompts, data["chosen"], *limits, desc="Scoring chosen"
    )
    r_rejected, len_rejected = score_answers(
        model, tokenizer, prompts, data["rejected"], *limits, desc="Scoring rejected"
    )

    correct = [float(c > r) for c, r in zip(r_chosen, r_rejected, strict=True)]
    # The baseline: the longer answer wins, and equal lengths are a coin flip
    longer = [
        1.0 if c > r else 0.5 if c == r else 0.0
        for c, r in zip(len_chosen, len_rejected, strict=True)
    ]

    model_scores, longer_scores = section_scores(correct, subsets), section_scores(longer, subsets)
    print(f"\n{'RewardBench':<12}{'Model':>8}{'Longer wins':>14}")
    for section in model_scores:
        print(f"{section:<12}{model_scores[section]:>8.1%}{longer_scores[section]:>14.1%}")

    print(f"\nAll {len(correct)} pairs, unweighted: {sum(correct) / len(correct):.1%}")
    print(f"  better answer is longer:  {mean_where(correct, [x == 1.0 for x in longer]):.1%}")
    print(f"  better answer is shorter: {mean_where(correct, [x == 0.0 for x in longer]):.1%}")


if __name__ == "__main__":
    main()
