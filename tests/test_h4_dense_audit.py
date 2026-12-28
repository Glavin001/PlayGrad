"""Offline snapshot and gradient-semantic tests. No environment trajectories."""

import csv

import jax
import numpy as np
import pytest
from nablapo.core import checkpoint
from nablapo.nets import actor

from playgrad.files import read, sha
from scripts import h4_dense_audit as d


def test_coverage_and_seed_groups():
    report = read(d.OUT / "audit.json")
    assert report["windows"] == sha(d.OUT / "windows.csv")
    assert report["script"] == sha("scripts/h4_dense_audit.py")
    assert report["inputs"] == sha("fixtures/variants.json")
    assert (
        report["n_full"],
        report["n_light"],
        report["n_pairs"],
        report["n_rollout"],
    ) == (3083, 2092, 2091, 2827)
    with (d.OUT / "windows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3072
    for seed in d.SEEDS:
        cohort = [r for r in report["rows"] if r["seed"] == seed]
        assert len(cohort) == 4
        assert {r["method"] for r in cohort} == {*d.METHODS, "lr"}
        rate = next(r for r in cohort if r["method"] == "lr")
        assert rate["stats"]["target_max_error"]["max"] < 1e-6
        for key in ("actor_zero", "critic_zero", "first_starts"):
            assert len({r[key] for r in cohort if r[key] is not None}) == 1
    for run in report["rows"]:
        assert run["receipt"] == sha(d.ROOT / run["name"] / "receipt.json")
        data = [r for r in rows if r["run"] == run["name"]]
        assert [int(r["update"]) for r in data] == list(range(1, 257))
        assert (
            int(max(data, key=lambda r: float(r["thrust_rms"]))["update"])
            == run["peak"]
        )
        for row in data:
            assert float(row["raw_delta"]) == pytest.approx(
                float(row["normalization_delta"]) + float(row["weight_delta"]), abs=1e-9
            )
            target = run["method"] in ("nablapo", "lr")
            assert bool(row["actor_gradient_l2"]) != target
            assert bool(row["action_l2"]) == bool(row["regression_loss"]) == target


def test_detect_corrupt_optimizer_and_live_rng():
    z, _ = d.Receipt("dense-ppo-92").snapshot("full", 41)
    stream = jax.device_get(d.random_stream(92))
    table = d.variants()
    d.count_check(z, 41, "ppo")
    d.rollout_check(z, 41, stream, table, True)
    wrong = dict(z)
    wrong["optimizer/[1][0].count"] = 0
    with pytest.raises(ValueError, match="optimizer"):
        d.count_check(wrong, 41, "ppo")
    wrong["state/.key"] = z["state/.key"][::-1]
    with pytest.raises(ValueError, match="live row RNG"):
        d.rollout_check(wrong, 41, stream, table, True)


def test_large_update_targets_and_restored_actor():
    r = d.Receipt("dense-nablapo-93")
    tape = r.arrays("windows.npz")
    z, _ = r.snapshot("full", 34)
    target = d.target_stats(tape, 33, r.json("config.json")["values"], z)
    assert target["target_max_error"] < 1e-6
    obs = d.variants()[2]
    template = actor.init(jax.random.PRNGKey(0), d.SPEC)
    policy = checkpoint.restore(z, "actor", template)
    actual = d.APPLY(policy, obs, obs[:, :0])
    np.testing.assert_allclose(
        d.np_forward(policy, obs), actual[:, 0], atol=5e-6, rtol=5e-6
    )
    z["target_buffer/['tgt']"][0, 0, 0, 0] += 0.1
    with pytest.raises(AssertionError):
        d.target_stats(tape, 33, r.json("config.json")["values"], z)
