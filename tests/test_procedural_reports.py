"""Cheap evidence checks independent of the slower generator and native workers."""
from pathlib import Path

import numpy as np

from playgrad.files import read, sha
from playgrad.procedural.coverage import CATEGORICAL, CONTINUOUS
from playgrad.procedural import MUTATIONS
from scripts.procedural_controls import CONTROLS

OUT = Path("reports/procedural-sweep")


def test_unfiltered_cpu_sweep():
    report = read(OUT / "summary.json")
    assert report["structural_and_execution_passed"]
    assert report["filter"] == "off" and report["blind_reserved"]
    assert report["checked_named"] == 74
    assert report["distinct_reset_scenes"] == report["distinct_reset_seeds"] == 36000
    assert report["collisions"] == report["mutation_leaks"] == []
    passes = []
    for size in "sml":
        data = read(OUT / f"{size}.json")
        assert not data["errors"] and not data["named_matches"]
        assert data["independent_original"] == 10000
        assert data["exact_against_original"] == dict(heldout=1000, mutations=1000)
        assert set(MUTATIONS) == {name for seq in data["sequences"] for name in seq.split("+")}
        assert sum(data["sequences"].values()) == 1000
        for bucket, row in data["summary"].items():
            n = 10000 if bucket == "heldout" else 1000
            assert n == row["attempted"] == row["valid"] == row["compiled"] == row["executed"]
            assert sum(row["outcomes"].values()) == n
            assert row["rejected"] == row["failed"] == 0
        features = data["features"]["features"]
        assert set(features) == set(CATEGORICAL + CONTINUOUS)
        for feature in CATEGORICAL:
            row = features[feature]
            a, b = row["port"], row["original"]
            assert sum(a.values()) == sum(b.values()) == 10000
            tv = sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 20000
            assert abs(row["tv"] - tv) < 1e-12
        for name, row in features.items():
            assert row["passed"] == (row["tv" if name in CATEGORICAL else "ks"] <= .05)
        passes.append(all(row["passed"] for row in features.values()))
    assert report["feature_distribution_passed"] == all(passes)


def test_heldout_episode_records():
    for size in "sml":
        path = OUT / f"{size}-scores.npz"
        report = read(OUT / f"{size}-controls.json")
        assert sha(path) == report["traces"]
        n = report["episodes_per_policy"]
        assert n == report["exact_paired_resets"] == 128
        with np.load(path, allow_pickle=False) as traces:
            np.testing.assert_array_equal(traces["port_hashes"], traces["heldout_hashes"])
            assert not set(traces["port_hashes"]) & set(traces["oracle_hashes"])
            for split, label in (("port", "port"), ("heldout", "paired"), ("oracle", "independent")):
                rewards = traces[split+"_rewards"]
                events = traces[split+"_events"]
                steps = traces[split+"_steps"]
                assert rewards.shape == (n, len(CONTROLS), 256)
                assert np.isfinite(rewards).all()
                assert ((steps > 0) & (steps <= 256)).all()
                assert (steps[events == 0] == 256).all()
                assert (rewards[np.arange(256) >= steps[..., None]] == 0).all()
                for j, policy in enumerate(CONTROLS):
                    stats = report["policies"][policy][label]
                    assert stats["wins"] == (events[:, j] == 1).sum()
                    assert stats["losses"] == (events[:, j] == -1).sum()
                    assert stats["timeouts"] == (events[:, j] == 0).sum()
                    np.testing.assert_allclose(stats["mean_score"], rewards[:, j].sum(1).mean(), atol=1e-6)
