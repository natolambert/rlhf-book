"""Tests for the RewardBench section scores. No downloads and no model."""

import pytest

from reward_models.eval_rewardbench import SECTIONS, section_scores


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
