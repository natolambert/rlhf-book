"""Tests for swappable reward-model scoring in rejection sampling.

No downloads and no real model.
"""

import hashlib
import json
from pathlib import Path

import pytest
import torch
import yaml
from rich.console import Console

from rejection_sampling.config import Config
from rejection_sampling.preprocess import score_rollouts
from rejection_sampling.scoring import RewardScorer, scoring_messages
from rejection_sampling.utils import ACEMATH_SYSTEM_PROMPT, cache_key, rollout_key


CONFIG_DIR = Path(__file__).resolve().parents[1] / "rejection_sampling" / "configs"


def load(name: str) -> Config:
    with open(CONFIG_DIR / name) as f:
        return Config(**yaml.safe_load(f))


def load_book_rm(folder: Path, head: bytes = b"head") -> Config:
    """The book RM config pointed at a stand-in for a saved reward model."""
    (folder / "reward_head.pt").write_bytes(head)
    cfg = load("top_per_prompt_book_rm.yaml")
    return cfg.model_copy(update={"reward_model_name": str(folder)})


def legacy_cache_key(cfg: Config) -> str:
    """The cache key as computed before reward_model_type existed."""
    payload = {
        "reward_model_name": cfg.reward_model_name,
        "model_name": cfg.model_name,
        "dataset_name": cfg.data.name,
        "dataset_subset": cfg.data.subset,
        "train_split": cfg.data.train_split,
        "max_train_samples": cfg.data.max_train_samples,
        "num_completions_per_prompt": cfg.num_completions_per_prompt,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "top_k": cfg.top_k,
        "min_p": cfg.min_p,
        "max_new_tokens": cfg.max_new_tokens,
        "seed": cfg.seed,
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def test_acemath_cache_key_is_unchanged() -> None:
    for name in ["top_per_prompt.yaml", "random_per_prompt.yaml", "top_k_overall.yaml"]:
        cfg = load(name)
        assert cache_key(cfg) == legacy_cache_key(cfg)


def test_swapping_the_reward_model_reuses_rollouts_but_not_scores(tmp_path: Path) -> None:
    acemath = load("top_per_prompt.yaml")
    for other in [load("top_per_prompt_skywork.yaml"), load_book_rm(tmp_path)]:
        assert rollout_key(other) == rollout_key(acemath)
        assert cache_key(other) != cache_key(acemath)


def test_reward_model_type_and_system_prompt_enter_the_cache_key(tmp_path: Path) -> None:
    book = load_book_rm(tmp_path)
    hub = book.model_copy(update={"reward_model_type": "sequence_classification"})
    with_system = book.model_copy(update={"reward_use_system_prompt": True})
    assert len({cache_key(book), cache_key(hub), cache_key(with_system)}) == 3


def test_retraining_the_book_rm_in_place_changes_the_cache_key(tmp_path: Path) -> None:
    first = cache_key(load_book_rm(tmp_path, head=b"first run"))
    assert cache_key(load_book_rm(tmp_path, head=b"first run")) == first
    assert cache_key(load_book_rm(tmp_path, head=b"second run")) != first


def test_missing_book_rm_fails_before_generation(tmp_path: Path) -> None:
    cfg = load("top_per_prompt_book_rm.yaml")
    cfg = cfg.model_copy(update={"reward_model_name": str(tmp_path / "missing")})
    with pytest.raises(FileNotFoundError, match="save_model: true"):
        cache_key(cfg)


def test_scoring_messages_system_prompt_is_optional() -> None:
    with_system = scoring_messages("Q", "A", use_system_prompt=True)
    without = scoring_messages("Q", "A", use_system_prompt=False)
    assert with_system[0] == {"role": "system", "content": ACEMATH_SYSTEM_PROMPT}
    assert [m["role"] for m in without] == ["user", "assistant"]


def fake_scorer(padding_side: str) -> RewardScorer:
    """Reward = the last real token id, read the way each model kind reads it."""

    def forward(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if padding_side == "left":
            return input_ids[:, -1].float()
        last = attention_mask.sum(dim=1) - 1
        return input_ids[torch.arange(input_ids.size(0)), last].float()

    def encode(question: str, completion: str) -> list[int]:
        return [1] * len(question) + [int(completion)]

    return RewardScorer(
        name="fake",
        padding_side=padding_side,
        pad_token_id=0,
        device=torch.device("cpu"),
        encode=encode,
        forward=forward,
    )


def test_pad_batch_pads_on_the_requested_side() -> None:
    left_ids, left_mask = fake_scorer("left").pad_batch([[5], [6, 7, 8]])
    right_ids, right_mask = fake_scorer("right").pad_batch([[5], [6, 7, 8]])
    assert left_ids.tolist() == [[0, 0, 5], [6, 7, 8]]
    assert left_mask.tolist() == [[0, 0, 1], [1, 1, 1]]
    assert right_ids.tolist() == [[5, 0, 0], [6, 7, 8]]
    assert right_mask.tolist() == [[1, 0, 0], [1, 1, 1]]


def test_score_rollouts_keeps_prompt_and_completion_order() -> None:
    prompts = [{"question": "a much longer question", "gold": "1"}, {"question": "q", "gold": "2"}]
    completions = [["3", "9", "4"], ["7", "2", "8"]]
    cfg = load("top_per_prompt.yaml").model_copy(update={"score_batch_size": 2})
    for side in ["left", "right"]:
        rewards = score_rollouts(fake_scorer(side), prompts, completions, cfg, Console(quiet=True))
        assert rewards == [[3.0, 9.0, 4.0], [7.0, 2.0, 8.0]]
