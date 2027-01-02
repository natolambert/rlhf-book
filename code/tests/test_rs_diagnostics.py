"""Tests for the reward-vs-correctness diagnostic on a tiny hand-made cache."""

import json
from pathlib import Path

import pytest


pytest.importorskip("matplotlib")
pytest.importorskip("pandas")

from rejection_sampling.diagnostics import load_rollouts, per_row_winrate  # noqa: E402


def winrate(tmp_path: Path, rows: list[tuple[list[str], list[float]]]) -> dict:
    path = tmp_path / "cache.jsonl"
    records = [{"answer": "1", "completions": c, "rewards": r} for c, r in rows]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return per_row_winrate(load_rollouts(path))


def test_per_row_winrate_on_known_rows(tmp_path: Path) -> None:
    right, wrong, long_wrong = r"\boxed{1}", r"\boxed{22}", r"so it is \boxed{2}"
    stats = winrate(
        tmp_path,
        [
            ([right, wrong, long_wrong, long_wrong], [3.0, 2.0, 1.0, 3.0]),  # one tie
            ([right, right, right, long_wrong], [0.0, 0.0, 0.0, 1.0]),
            ([right, right, right, right], [9.0, 1.0, 1.0, 1.0]),  # not decidable
        ],
    )
    assert stats["decidable_prompts"] == 2
    assert stats["top_hit_rate"] == 0.5
    assert stats["random_hit_rate"] == 0.5  # (1/4 + 3/4) / 2
    assert stats["pairwise_accuracy"] == pytest.approx(2.5 / 6)
    assert stats["shortest_hit_rate"] == 1.0
    assert stats["longest_hit_rate"] == 0.0
    assert stats["gap_ci_low"] <= 0.0 <= stats["gap_ci_high"]


def test_per_row_winrate_without_decidable_rows(tmp_path: Path) -> None:
    stats = winrate(tmp_path, [([r"\boxed{1}"] * 2, [1.0, 2.0])])
    assert stats["decidable_prompts"] == 0
    assert stats["top_hit_rate"] != stats["top_hit_rate"]  # nan
