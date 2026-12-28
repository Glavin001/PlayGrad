"""Original Jax2D evaluation with deliberately synthetic policy weights."""

import contextlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from playgrad.families import PACKAGE_FILES, digest, inputs
from playgrad.files import read, sha, write
from playgrad.levels import Level
from reference import family_eval
from reference.family_eval import compare


def make_case(tmp_path):
    level = Level("s/h2_one_wheel_car")
    pkg = tmp_path / "package"
    write(pkg / "case.json", {"level": level.level_id, "scene": level.scene, "reset": level.reset()})
    write(pkg / "reference.json", {})
    (pkg / "model.xml").write_text(level.xml)
    info = {
        "active": inputs(level)[0],
        "scene_sha256": digest(level.scene),
        "xml_sha256": digest(level.xml),
        "dynamic_ids": list(level.slots),
    }
    write(
        pkg / "manifest.json",
        {"files": {k: sha(pkg / k) for k in PACKAGE_FILES}, "version": 1, "info": info},
    )
    root = tmp_path / "mock"
    write(root / "training.json", {**info, "level": level.level_id, "updates": 1, "method": "test_double"})
    width = 4 * len(level.goal_pairs) + 5 * len(level.moving)
    spec = {
        "family": "mlp",
        "activation": "silu",
        "hist_dim": width,
        "norm": "none",
        "input_norm": True,
        "goal_dim": 0,
        "input_norm_eps": 1e-8,
        "hidden": [],
    }
    write(root / "policy_spec.json", {"network": spec})
    (root / "ckpt").mkdir()
    for step in [0, 1]:
        net = np.zeros((width, 1), np.float32)
        net[0, 0] = 0.1 * step
        net[2, 0] = 0.2 * step
        np.savez(
            root / f"ckpt/actor_{step:06d}.npz",
            **{
                "actor/['obs_norm'][0]": np.zeros(width, np.float32),
                "actor/['obs_norm'][1]": np.ones(width, np.float32),
                "actor/['net'][0][0]": net,
                "actor/['net'][0][1]": np.array([0.1 * step], np.float32),
            },
        )
    return pkg, root


def verify(out):
    report = read(out / "original.json")
    assert report["restore"]["matching_leaves"] > 0
    assert report["reset_max_error"] <= 1.0e-6
    for name in ("initial", "trained"):
        rows = read(out / f"original-{name}.json")
        assert len(rows) == report[name]["trials"] == 33
        assert report[name]["variants"]["trials"] == 32
        assert report[name]["contact_steps"] > 0
        for row in rows:
            assert len(row["actions"]) == len(row["contacts"]) == len(row["rewards"])
            assert row["score"] == pytest.approx(sum(row["rewards"]))
            assert row["steps"] == len(row["scores"])
            assert row["score"] == row["scores"][-1]
            assert row["terminated"] != row["truncated"]
            assert bool(row["event"]) == row["terminated"]
            assert np.count_nonzero(np.array(row["actions"])[:, 1:]) == 0
        if name == "initial":
            assert not np.any(rows[0]["actions"])
        else:
            assert np.ptp(np.asarray(rows[0]["actions"])[:, 0]) > 1.0e-4
        assert compare(rows, rows)["same_event"] == 33
        with pytest.raises(ValueError, match="Velocity"):
            compare(rows, list(reversed(rows)))


def test_actor_feedback_and_stopping(tmp_path, monkeypatch):
    pkg, root = make_case(tmp_path)
    level = Level("s/h2_one_wheel_car")

    def exchange(msg):
        if "slots" in msg:
            exchange.v = msg["velocity"]
            exchange.q = np.tile(level.reset()["q"], (66, 1))
            exchange.step = 0
            return {
                "q": exchange.q,
                "v": exchange.v,
                "limit": level.params["max_timesteps"],
                "frame_skip": level.fixed["frame_skip"],
                "pairs": [[0, 5]],
            }
        exchange.step += 1
        exchange.q[:, 3] -= 0.02
        done = [exchange.step >= 2 + i % 3 for i in range(66)]
        event = [int(d) * (1 if i % 2 else -1) for i, d in enumerate(done)]
        return {
            "q": exchange.q,
            "v": exchange.v,
            "reward": event,
            "event": event,
            "done": done,
            "contact": [[0]] * 66,
            "restore": {"matching_leaves": 1} if exchange.step == 4 else None,
        }

    monkeypatch.setattr(family_eval, "worker", lambda: contextlib.nullcontext(exchange))
    out = tmp_path / "result"
    report = family_eval.evaluate(pkg, root, out)
    assert report["initial"]["hazards"] == 17
    assert report["trained"]["successes"] == 17
    verify(out)


if __name__ == "__main__":
    # Standalone integration check. Compiling Jax2D can take a minute on two cores.
    with tempfile.TemporaryDirectory() as d:
        pkg, root = make_case(Path(d))
        out = Path(d) / "result"
        subprocess.run(
            ["bash", "scripts/family_original.sh", str(pkg), str(root), str(out)], check=True, timeout=240
        )
        verify(out)
