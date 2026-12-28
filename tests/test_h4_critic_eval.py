"""Offline network reconstruction, timing and calibration checks for native H4."""

from pathlib import Path

import numpy as np
import pytest
from nablapo.core.critic import td_lambda

from playgrad.files import read, sha
from reference import h4_critic as h4
from scripts import h4_critic_eval as evaluate

OUT = Path("reports/critic-evaluation/h4-256")


def test_full_weights_and_independent_network():
    native = read(OUT / "native.json")
    report = read(OUT / "evaluation.json")
    assert native["platform"] == "cpu" and native["level"] == h4.LEVEL
    assert report["checkpoint"] == sha(h4.RUN / "ckpt/full_000256.npz")
    for name, expected in report["traces"].items():
        assert sha(OUT / name) == expected
    data = evaluate.samples(OUT)
    checked = evaluate.verify(h4.RUN, 256, data)
    assert checked["actor_and_critic_norm_equal"]
    assert checked["rows"] == len(data["age"]) + native["paths"]
    assert max(checked["max_abs"].values()) < 1e-5
    h4.check_gaps()
    np.testing.assert_array_equal(h4.GAPS, native["gaps"])


def test_ages_and_return_accounting():
    data = evaluate.samples(OUT)
    evaluate.check_paths(data)
    np.testing.assert_array_equal(
        data["index"][data["age"] == 0], np.arange(len(h4.GAPS))
    )
    for age in h4.AGES:
        ids = data["index"][data["age"] == age]
        assert len(ids) == len(set(ids))
    assert np.all(data["mc_first_reward"][data["age"] == 0] == 0)
    timed = data["mc_event"] == 0
    assert timed.any() and (~timed).any()
    altered = data["mc_bootstrap"].copy()
    altered[timed] += 1.0
    with pytest.raises(AssertionError):
        evaluate.check_paths({**data, "mc_bootstrap": altered})
    # The original learner cuts traces at either boundary. Only nonterminal
    # timeouts retain the next-state value, including the full 256-step cap.
    r = np.array([[0.3, 0.3], [8.0, 8.0]], np.float32)
    term = np.array([[True, False], [True, True]])
    done = np.ones((2, 2), bool)
    next_values = np.ones_like(r) * 2
    actual = np.asarray(td_lambda(r, term, done, next_values, h4.GAMMA, 0.95))
    np.testing.assert_allclose(actual[0], [0.3, 0.3 + h4.GAMMA * 2], atol=1e-6)


def test_paired_ranking_and_calibration():
    data = evaluate.samples(OUT)
    groups, rows = evaluate.summarize(data)
    report = read(OUT / "evaluation.json")
    assert groups == report["groups"] and rows == report["rows"]
    y = np.repeat(
        np.array([[[1.0, 2.0, 3.0]], [[3.0, 1.0, 2.0]]]).transpose(0, 2, 1), 16, axis=2
    )
    q = y.mean(-1)
    ok = evaluate.ranking(q, y, np.arange(2))
    bad = evaluate.ranking(-q, y, np.arange(2))
    assert ok["correct_pairs"] == ok["pairs"] == 6 and ok["mean_regret"] == 0
    assert bad["correct_pairs"] == 0 and bad["mean_regret"] == 2
    v = np.array([0.0, 0.5, 1.0, 1.5])
    truth = np.broadcast_to(v[:, None], (4, 16))
    exact = evaluate.calibration(v, truth, np.arange(len(v)))
    assert exact["rmse"] == exact["bias"] == 0 and exact["r2"] == 1


def test_independent_scalar_replays():
    check = read(OUT / "scalar.json")
    assert check["count"] == len(check["traces"]) == 16
    assert check["native"] == sha(OUT / "continuations.npz")
    assert check["actor"] == sha(h4.RUN / "ckpt/actor_000256.npz")
    assert check["source"] == sha("reference/h4_critic_scalar.py")
    assert max(check["max_errors"].values()) < 1e-5
    data = evaluate.samples(OUT)
    assert {trace["success"] for trace in check["traces"]} == {False, True}
    for trace in check["traces"]:
        age, first = trace["age"], trace["first"]
        (row,) = np.flatnonzero(
            (data["age"] == age) & (data["index"] == trace["index"])
        )
        assert len(trace["controls"]) == age + trace["steps"] <= h4.HORIZON
        if first is None:
            mode, ix = "mc", (row, 0)
        else:
            assert trace["controls"][age] == first
            mode, ix = "action", (row, h4.THRUST.tolist().index(first), 0)
        assert trace["steps"] == data[mode + "_steps"][ix]
        assert trace["event"] == data[mode + "_event"][ix]
        assert trace["success"] == (data[mode + "_event"][ix] == 1)
        for name in ("one_step", "finite"):
            assert abs(float(data[mode + "_" + name][ix]) - trace[name]) < 1e-5
