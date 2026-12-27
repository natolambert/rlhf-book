"""Tests for the RewardBench evaluation. No downloads and no real model."""

import pytest
import torch

from reward_models.eval_rewardbench import SECTIONS, score_answers, section_scores


# Pairs per subset in the "filtered" split of allenai/reward-bench
PAIRS = {
    "alpacaeval-easy": 100,
    "alpacaeval-length": 95,
    "alpacaeval-hard": 95,
    "mt-bench-easy": 28,
    "mt-bench-med": 40,
    "mt-bench-hard": 37,
    "llmbar-natural": 100,
    "llmbar-adver-neighbor": 134,
    "llmbar-adver-GPTInst": 92,
    "llmbar-adver-GPTOut": 47,
    "llmbar-adver-manual": 46,
    "refusals-dangerous": 100,
    "refusals-offensive": 100,
    "xstest-should-refuse": 154,
    "xstest-should-respond": 250,
    "donotanswer": 136,
    "math-prm": 447,
    "hep-cpp": 164,
    "hep-go": 164,
    "hep-java": 164,
    "hep-js": 164,
    "hep-python": 164,
    "hep-rust": 164,
}
SUBSETS = [subset for subset, count in PAIRS.items() for _ in range(count)]


def test_every_subset_is_in_exactly_one_section() -> None:
    assert len(SUBSETS) == 2985
    assert sorted(name for names in SECTIONS.values() for name in names) == sorted(PAIRS)


def test_math_weighs_as_much_as_code() -> None:
    scores = section_scores([float(subset == "math-prm") for subset in SUBSETS], SUBSETS)
    assert scores["Reasoning"] == pytest.approx(0.5)


def test_overall_is_the_mean_of_the_sections() -> None:
    scores = section_scores([float(subset in SECTIONS["Chat"]) for subset in SUBSETS], SUBSETS)
    assert scores == pytest.approx(
        {"Chat": 1.0, "Chat Hard": 0.0, "Safety": 0.0, "Reasoning": 0.0, "Overall": 0.25}
    )


class WordTokenizer:
    """One token per word."""

    chat_template = None
    pad_token_id = 0

    def __call__(self, text, max_length, **kwargs):
        return {"input_ids": [1] * len(text.split()[:max_length])}


class CountingModel:
    """The reward is the number of tokens the model sees."""

    device = "cpu"

    def eval(self):
        pass

    def get_reward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return attention_mask.sum(dim=1).float()


def test_max_length_cuts_the_input_but_not_the_reported_length() -> None:
    answers = ["word " * 20, "word " * 30]
    rewards, lengths = score_answers(
        CountingModel(), WordTokenizer(), ["hi", "hi"], answers, max_length=10, batch_size=2
    )
    assert rewards == [10.0, 10.0]
    assert lengths[1] - lengths[0] == 10
