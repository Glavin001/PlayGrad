"""Check that the dense scorer stays compatible with exported actors and original outcomes."""
from pathlib import Path

import numpy as np
import pytest

from playgrad.files import read, sha
from playgrad.inference import load
from reference import h4_dense as dense

RUN = Path("reports/modal/native-nablapo-001/task")
PREFLIGHT = Path("reports/h4-dense/preflight.json")


def test_batched_actor_matches_scalar_inference_before_clipping():
    ids = [32, 256]
    paths = [RUN/"ckpt/actor_000032.npz", RUN/"ckpt/full_000256.npz"]
    predict = dense.batch_actor([dense.weights(p, u) for p, u in zip(paths, ids)])
    x = np.random.default_rng(7).normal(size=(len(ids), 32, 4)).astype(np.float32)
    results = predict(x)
    for i, update in enumerate(ids):
        actor = load(RUN, update, raw=True)
        np.testing.assert_array_equal(results[i], [actor(row)[0] for row in x[i]])
    assert (abs(results) > 1).any()
    with pytest.raises(ValueError):
        dense.weights(paths[-1], 255)


def test_preflight_exact_equivalence_and_opening_controls():
    report = read(PREFLIGHT)
    ref = RUN/"curve/native-curve.json"
    assert report["reference_sha256"] == sha(ref)
    assert len(report["stages"]) == 9
    comparison = dense.compare(report["stages"], read(ref))
    assert comparison == report["comparison"]
    assert comparison["trials"] == 288 and comparison["differences"] == []
    assert report["transitions"] == dense.transitions(report["stages"])
    for s in report["stages"]:
        assert sha(RUN/"ckpt"/s["snapshot"]) == s["snapshot_sha256"]
        assert s["decisions"] == s["update"]*256
        assert s["fresh"]["trials"] == 32
        assert sum(s["fresh"][k] for k in ("successes", "hazards", "timeouts")) == 32
        for i, row in enumerate(s["fresh"]["rows"]):
            assert row["gap"] == dense.GAPS[i] and row["variant"] == i
            assert row["opening_thrust_unclipped"] == (1.+row["opening_raw"])/2
            assert row["opening_thrust"] == pytest.approx(np.clip(row["opening_thrust_unclipped"], 0., 1.))
            assert row["hazard"] == (row["event"] == -1)


def test_transitions_include_zero_net_swaps():
    stages = [{"update": i, "fresh":{"rows":[{"variant": j, "success": i == j} for j in range(2)]}}
              for i in range(2)]
    assert dense.transitions(stages) == [dict(previous=0, update=1, gained=[1], lost=[0], delta=0)]
