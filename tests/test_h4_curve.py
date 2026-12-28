"""Validate the bounded control run without starting the original simulator in core."""
from pathlib import Path

import numpy as np
import pytest

from playgrad.files import read, sha, write
from reference.h4_curve import endpoints, evaluate, panels, summarize, updates
from scripts.phase2 import native

RUN = Path("reports/modal/h4-ppo-001/task")
OUT = Path("reports/h4-curve-check")


def test_checkpoint_schedule_and_separate_destination(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        evaluate(RUN, RUN)
    write(tmp_path / "config.json", read(RUN / "config.json"))
    write(tmp_path / "resume.json", {"final_update": 256})
    (tmp_path / "ckpt").mkdir()
    for update in range(0, 257, 32):
        (tmp_path / f"ckpt/actor_{update:06d}.npz").touch()
    assert updates(tmp_path) == list(range(0, 257, 32))
    (tmp_path / "ckpt/actor_000096.npz").unlink()
    with pytest.raises(ValueError, match="checkpoint"):
        updates(tmp_path)


def test_native_curve_saved_checkpoint_outputs():
    stages = read(OUT / "native-curve.json")["stages"]
    assert [s["update"] for s in stages] == updates(RUN) == [0, 32, 64]
    canonical = read(RUN / "original.json")[0]["gap"]
    gaps = panels(canonical)
    np.testing.assert_array_equal(gaps[33:], np.random.default_rng(732255).uniform(.55, 1.55, 32))
    assert len(np.unique(gaps)) == 65
    for stage in stages:
        assert stage["actor_sha256"] == sha(RUN / f"ckpt/actor_{stage['update']:06d}.npz")
        for label, starts in (("development", gaps[:33]), ("fresh", gaps[33:])):
            split = stage[label]
            assert split["trials"] == len(starts)
            assert summarize(split["rows"]) == split
            for i, r in enumerate(split["rows"]):
                assert r["variant"] == i and r["gap"] == starts[i]
                assert r["terminated"] != r["truncated"]
                assert r["truncated"] == (r["steps"] == 256 and not r["event"])
                assert r["success"] == (r["event"] == 1)
                assert 0 <= r["effort"] <= r["thrust"] <= r["steps"] <= 256
                assert np.isfinite(r["score"])
    assert endpoints(stages) == read(OUT / "original.json")
    for label in ("initial", "trained"):
        assert native(OUT)[label]["successes"] == native(RUN)[label]["successes"]


def test_vmapped_native_endpoints_match_scalar_reference():
    scalar, vector = (read(path / "original.json") for path in (RUN, OUT))
    assert len(scalar) == len(vector) == 66
    for a, b in zip(scalar, vector, strict=True):
        assert a.keys() == b.keys()
        for k in ("actor", "variant", "gap", "success", "steps"):
            assert a[k] == b[k]
        assert abs(a["score"] - b["score"]) <= 1e-5
