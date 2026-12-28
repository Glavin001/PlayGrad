"""Audit only. No remote resources, credentials or NVIDIA runtime."""

import json
import sys
from importlib.machinery import PathFinder
from pathlib import Path
from zipfile import ZipFile

import pytest

from playgrad.files import sha
from scripts import native_ppo_plan as plan
from scripts import native_ppo_worker as worker


def test_supplement_respects_control_image():
    assert plan.extra() == plan.OVERLAY.read_text()
    extra = plan.packages(plan.OVERLAY)
    assert not extra.keys() & plan.packages("locks/cuda-linux-x86_64.txt").keys()
    assert all(
        extra[k].startswith(f"{k}=={v} ")
        for k, v in (("flax", "0.12.6"), ("distrax", "0.1.9"), ("jax2d", "1.0.1"))
    )


def test_no_path_escape_or_replacement(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    lock = Path(plan.OVERLAY)
    lock.parent.mkdir()
    lock.write_text("locked")
    Path("expected.json").write_text("{}")
    for name in ("../escape", "jax/lib.py", "startup.pth", "numpy/core.py"):
        with ZipFile("ppo.zip", "w") as z:
            z.writestr(name, b"bad")
        spec = {
            "overlay_sha256": sha("ppo.zip"),
            "expected_sha256": sha("expected.json"),
            "lock_sha256": sha(lock),
        }
        with pytest.raises(ValueError, match="Invalid additional"):
            worker.activate(tmp_path / "deps", spec)
        assert not (tmp_path / "escape").exists()


def test_overlay_precedes_inherited_pydantic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stdlib = str(tmp_path / "python3.12")
    inherited = Path(stdlib) / "site-packages"
    package = "pydantic/__init__.py"
    (inherited / package).parent.mkdir(parents=True)
    (inherited / package).write_text("raise ImportError")
    monkeypatch.setattr(sys, "path", [stdlib, str(inherited)])
    assert PathFinder.find_spec("pydantic", sys.path).origin == str(inherited / package)
    lock = Path(plan.OVERLAY)
    lock.parent.mkdir()
    lock.write_text("locked")
    Path("expected.json").write_text("{}")
    with ZipFile("ppo.zip", "w") as z:
        z.writestr(package, b"ValidationInfo = object")
    extra = tmp_path / "extra"
    worker.activate(
        extra,
        {
            "overlay_sha256": sha("ppo.zip"),
            "expected_sha256": sha("expected.json"),
            "lock_sha256": sha(lock),
        },
    )
    assert (
        sys.path.index(stdlib)
        < sys.path.index(str(extra))
        < sys.path.index(str(inherited))
    )
    assert PathFinder.find_spec("pydantic", sys.path).origin == str(extra / package)
    assert (inherited / package).read_text() == "raise ImportError"


def test_checked_settings(tmp_path, monkeypatch):
    settings = json.loads(
        Path("reports/official/families/ppo/settings.json").read_text()
    )
    cfg = settings["profiles"]["matched"]["example"]["normalized"]
    monkeypatch.chdir(tmp_path)
    Path("expected.json").write_text(json.dumps(cfg))
    public = worker.validate(cfg)
    assert (
        public["num_train_envs"] == 2048
        and public["num_steps"] == 64
        and public["num_updates"] == 81920
    )
    assert all("/" not in str(v) for v in public.values())
    for field, drift in (
        ("num_train_envs", 32),
        ("lr", 1e-4),
        ("dense_reward_scale", 0.2),
        ("seed", 92),
    ):
        with pytest.raises(ValueError, match=field):
            worker.validate({**cfg, field: drift})


def test_actual_cpu_checkpoint_rehearsal():
    root = Path("reports/official/families/bridge")
    result = json.loads((root / "cpu-update.json").read_text())
    initial, final = result["checkpoints"]
    assert result["source"] == "cpu_mujoco_fixture" and result["platform"] == "cpu"
    assert result["schedule_updates"] == 81920 and result["rng_verified"]
    assert all(
        row["bitwise_roundtrip"] and row["runner_leaves"] == 111
        for row in (initial, final)
    )
    assert final["decisions"] == 131072 and final["optimizer_steps"] == 256
    assert initial["params_sha256"] != final["params_sha256"]
    assert (
        initial["params_sha256"]
        == json.loads((root / "check.json").read_text())["trace"][
            "actor_and_critic_sha256"
        ]
    )
