"""Dense family PPO contract with a small CPU test double."""

import numpy as np
import pytest
from nablapo.core import checkpoint

from playgrad import family_task as ft
from playgrad.files import read, sha
from playgrad.levels import Level
from scripts.family_ppo import train
from tests.test_family_task import Double, packaged


@pytest.mark.parametrize("name", ["m/arm_left", "s/h2_one_wheel_car"])
def test_family_ppo(tmp_path, monkeypatch, name):
    from nablaengine import jax_ffi

    from scripts.gpu_worker import check_ppo

    monkeypatch.setattr(ft, "Engine", Double)
    monkeypatch.setattr(ft, "require_cuda", lambda: None)
    monkeypatch.setattr(jax_ffi, "read_diagnostics", lambda **kw: {})
    package = packaged(Level(name), tmp_path / "package")
    out = tmp_path / "task"
    settings = train(package, 90, out, 2)
    check_ppo(out, 2)
    assert (
        settings["method"] == "ppo"
        and settings["transitions"] == 256
        and settings["actor_change"] > 0
    )
    with np.load(out / "windows.npz") as tape:
        assert tape["r"].shape == (2, 4, 32)
        np.testing.assert_array_equal(tape["term_age"][1, 0], 4)
        assert tape["action"].shape[-1] == len(settings["active"])
        assert tape["commands"].shape[-1] == 6
    history = read(out / "history.json")
    for i, row in enumerate(history["rows"]):
        full = out / f"ckpt/full_{i:06d}.npz"
        assert sha(full) == row["full"]
        arrays, _ = checkpoint.read(full)
        assert set(checkpoint.names(arrays)) == {
            "params",
            "optimizer",
            "key",
            "state",
            "pool",
            "norm",
        }
