"""Run matched family training on a deliberately small differentiable CPU double."""

import numpy as np
import pytest
from nablapo.core import checkpoint

from playgrad import family_task as ft
from playgrad.files import read, sha
from playgrad.levels import Level
from scripts import family_dense
from tests.test_family_task import Double, packaged


@pytest.mark.parametrize(
    "method,level_id", [("nablapo", "s/h2_one_wheel_car"), ("shac", "m/arm_left")]
)
def test_all_live_windows_and_checkpoints(tmp_path, monkeypatch, method, level_id):
    from nablaengine import jax_ffi

    monkeypatch.setattr(ft, "Engine", Double)
    monkeypatch.setattr(ft, "require_cuda", lambda: None)
    monkeypatch.setattr(jax_ffi, "read_diagnostics", lambda **kw: {})
    package = packaged(Level(level_id), tmp_path / "package")
    run = tmp_path / "run"
    report = family_dense.train(package, 90, run, 2, method)
    assert report["checkpoints"] == [0, 1, 2] and report["uninterrupted"]
    history = read(run / "history.json")
    assert history["windows"] == sha(run / "windows.npz")
    with np.load(run / "windows.npz", allow_pickle=False) as f:
        assert f["r"].shape == (2, 4, 32)
        np.testing.assert_array_equal(f["term_age"][0, 0], 0)
        assert ("grad_a" in f) == (method == "nablapo")
    keys = []
    for u, row in enumerate(history["rows"]):
        full = run / f"ckpt/full_{u:06d}.npz"
        actor = run / f"ckpt/actor_{u:06d}.npz"
        assert row["actor"] == sha(actor) and row["full"] == sha(full)
        arrays, meta = checkpoint.read(full)
        assert meta["env_steps"] == row["env_steps"] == 128 * u
        required = {
            "actor",
            "cnorm",
            "critic",
            "opt_actor",
            "opt_critic",
            "key",
            "state",
            "probs",
            "sampler",
        }
        if method == "nablapo":
            required.update({"target_buffer", "opt_targets"})
            assert arrays["target_buffer/['it']"] == u
        assert set(checkpoint.names(arrays)) == required
        for name, v in checkpoint.read(actor)[0].items():
            np.testing.assert_array_equal(arrays[name], v)
        keys.append(tuple(arrays["key/"]))
    assert len(set(keys)) == 3


@pytest.mark.parametrize("name", ["wheel", "arm"])
def test_preflight(name):
    from pathlib import Path

    from reference.family_dense import compare, transitions

    result = read(f"reports/dense/family-{name}-preflight.json")
    assert (
        result["comparison"]
        == compare(Path(result["run"]), result["stages"])
        == {"trials": 165, "differences": []}
    )
    assert transitions(result["stages"]) == result["transitions"]
    for stage in result["stages"]:
        assert stage["all"]["trials"] == 33 and stage["fresh"]["trials"] == 32
        assert (
            stage["all"]["successes"]
            == stage["fresh"]["successes"] + stage["canonical"]["success"]
        )
