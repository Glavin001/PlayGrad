"""Replay protocol drift and count integrity. No training, sampling or network."""

from types import SimpleNamespace

import numpy as np
import pytest

from playgrad.files import read, sha
from scripts.official_kinetix_random import (
    ATTEMPTS,
    BASE,
    HASHES,
    LEVELS,
    POLICY_KEY,
    SIZES,
    rates,
)


def test_full_protocol_preflight():
    data = read(BASE / "random_preflight.json")
    assert data["simulator_steps_executed"] == 0
    assert len(data["profiles"]) == 6
    assert {(r["agent"], r["size"]) for r in data["profiles"]} == {(a, s) for a in HASHES for s in SIZES}
    records = read(BASE / "evidence.json")["agents"]
    for r in data["profiles"]:
        assert r["script_sha256"] == sha("scripts/official_kinetix_random.py")
        assert r["legacy_entity_id"] == (r["agent"] == "sfl-paper")
        assert r["level_count"] == LEVELS == 512 and r["attempts_per_level"] == ATTEMPTS == 5
        assert r["level_key"] == 100 and r["evaluation_key"] == POLICY_KEY == 1
        assert r["card_evaluation_key"] == "undocumented"
        assert r["card_target"] == records[r["agent"]]["targets"]["random"][r["size"]]
        assert (
            r["filter_levels"] and r["level_filter_sample_ratio"] == 2 and r["level_filter_n_steps"] == 64
        )
        assert r["output_shapes"] == {
            "episode_solve_rates": [512],
            "episode_lengths": [512],
            "episode_returns": [512],
            "episode_solve_rates_best_of_k": [],
        }


def test_native_score_uses_first_episode_probability():
    scores = np.zeros(512, np.float32)
    scores[:4] = [1, 0.2, 0, 0.4]
    x = SimpleNamespace(
        episode_solve_rates=scores,
        episode_returns=np.full(512, -0.2),
        episode_lengths=np.full(512, 256.0),
        episode_solve_rates_best_of_k=3 / 512,
    )
    result = rates(x)
    assert result["wins_by_level"][:4] == [5, 1, 0, 2]
    assert result["solve_rate"] == 8 / 2560
    assert result["fraction_solved_at_least_once"] == 3 / 512
    x.episode_solve_rates_best_of_k = 2 / 512
    with pytest.raises(AssertionError):
        rates(x)
    scores[2] = 0.11
    with pytest.raises(AssertionError):
        rates(x)
    scores[2] = np.nan
    with pytest.raises(ValueError):
        rates(x)


def test_scored_panels_match_ledger():
    from scripts.official_kinetix_random_report import digests, render

    root = BASE / "random"
    assert (root / "README.md").read_text() == render(root)
    assert read(root / "digests.json") == digests(root)
    for path in root.glob("*/resources.json"):
        row = read(path)
        assert row["cpu_quota_us"] > 0 and row["cpu_period_us"] > 0
        assert row["memory_peak_bytes"] > 0
        assert row["wall_s"] <= 555
        if row["exit_code"] == 0:
            result = read(path.with_name("result.json"))
            assert result["setup_and_sampling_s"] > 0
            assert result["evaluation_s"] > 0
            assert len(result["results"]["wins_by_level"]) == 512
