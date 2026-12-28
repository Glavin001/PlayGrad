"""Verify gameplay cues on the public RGB path, with diagnostics disabled."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from playgrad import threed
from playgrad.files import read
from playgrad.pixels import Renderer
from scripts.render_camera import ACTIONS, EXTRA, GAME, SEEDS
from scripts.render_metrics import arr, flag, score_pairs

REPORT = Path("reports/render")


@pytest.fixture(scope="module")
def renderer():
    with Renderer() as renderer:
        yield renderer


def test_native_camera_samples():
    rows = read(REPORT / "camera-probes.json")
    data = read(REPORT / "landmarks.json")["player"]["3d_movement"]
    for size in ("full", "low"):
        samples = rows[size]["rows"]
        assert len(samples) == (1 + len(ACTIONS)) * len(SEEDS)
        metrics = rows[size]["summary"]
        for k, value in score_pairs(samples).items():
            assert metrics[k] == value
        assert samples[0] == {**data[size], "case": "42-0"}
    assert not rows["full"]["summary"]["disagreements"]
    assert not rows["low"]["summary"]["disagreements"]
    assert rows["full"]["summary"]["p95"] < 0.01
    assert rows["low"]["summary"]["p95"] < 0.01
    assert rows["full"]["summary"]["both"] == 30
    assert rows["low"]["summary"]["both"] >= 28


def test_movement_baseline_and_comparison():
    assert not set(SEEDS).intersection(EXTRA)
    before = read(REPORT / "camera-before-mesh.json")
    today = read(REPORT / "camera-probes.json")
    assert before["records"] == today["records"]
    for case, hashes in before["rgb"].items():
        for field in ("native", "rl"):
            assert today["rgb"][case][field] == hashes[field]
    for size in ("full", "low_cloth"):
        assert today[size]["summary"]["p95"] < before[size]["summary"]["p95"]
    for kind, path in (
        ("training", "movement-before-mesh-96.png"),
        ("viewer", "movement-before-mesh.png"),
    ):
        assert (
            sha256(arr(REPORT / path).tobytes()).hexdigest()
            == before["rgb"]["42-0"][kind]
        )


@pytest.mark.parametrize("name,seeds", [("camera", SEEDS), ("camera-extra", EXTRA)])
def test_public_batches_match_independent_camera_probes(renderer, name, seeds):
    # Exercise multiple batches and serial image decodes on a shared canvas.
    report = read(REPORT / f"{name}-probes.json")
    assert report["seeds"] == list(seeds) and report["actions"] == list(ACTIONS)
    assert not report["mismatches"]
    states = {}
    for seed in seeds:
        s = threed.reset(GAME, seed)
        states[f"{seed}-0"] = s
        for i, action in enumerate(ACTIONS, 1):
            s = threed.step(GAME, s, action)
            states[f"{seed}-{i}"] = s
    assert set(states) == set(report["records"]) == set(report["rgb"])
    for key, state in states.items():
        pose = report["records"][key]
        current = {**state, "fov": 70, "time_ms": state["ticks"] * 1000 / 60}
        for field in ("time_ms", "x", "z", "pitch", "yaw", "fov", "goal"):
            np.testing.assert_allclose(current[field], pose[field], rtol=0, atol=1e-8)
    rows = report["low"]["rows"]
    frames = renderer.frames("player1/" + GAME, list(states.values()))
    assert [flag(rgb) for rgb in frames] == [row["port"] for row in rows]
    for key, frame in zip(states, frames, strict=True):
        assert sha256(frame.tobytes()).hexdigest() == report["rgb"][key]["training"]
    for size in ("full", "low", "full_cloth", "low_cloth"):
        samples = report[size]["rows"]
        assert [s["case"] for s in samples] == list(states)
        for field, value in score_pairs(samples).items():
            assert report[size]["summary"][field] == value
        assert all(
            (p["port"]["pixels"] >= 4) == (p["original"]["pixels"] >= 4)
            for p in samples
        )
        if seeds == EXTRA and size != "low_cloth":
            assert report[size]["summary"]["both"] == 29
            assert report[size]["summary"]["outside"] == 0
    for row in report["low_cloth"]["rows"]:
        for field in ("original", "port"):
            count = report["cloth_outside_full_mask"][row["case"]][field]
            assert 0 <= count <= row[field]["pixels"]


def test_flag_in_view_and_out_of_view(renderer):
    task = "player1/" + GAME
    s = threed.reset(GAME, 42)
    frames = list(renderer.trajectory(task, s, ACTIONS))
    first = frames[0][0]
    np.testing.assert_array_equal(first, arr(REPORT / "training" / (task + ".png")))
    assert flag(first)["pixels"] >= 40
    assert flag(frames[2][2])["pixels"] == 0
    assert flag(frames[3][2])["pixels"] >= 4
    wider = renderer.frame(task, dict(s, fov_offset=8))
    assert flag(wider)["center"][0] > flag(first)["center"][0]


def test_depth_occlusion_and_camera_arm(renderer):
    game = "base_3d_navigate_chase"
    task = "player1/" + game
    # Looking east down the street. A house hides the target in both cases.
    base = dict(threed.reset(game), x=3, z=8, yaw=0, pitch=0.23)
    states = [dict(base, target=[a, b]) for a, b in ((12, 8), (12, 9), (4, 8))]
    a, b, c = renderer.frames(task, states)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    # With a wall behind the avatar, retract the camera instead of drawing
    # the inside of a wall over the playable area.
    near = dict(base, x=11.1, target=[14, 8])
    d, e = renderer.frames(task, [near, dict(near, target=[14, 9])])
    assert not np.array_equal(d, e)


@pytest.mark.parametrize(
    "mode,change",
    [
        ("duel", {"held": True, "charge": 0.4}),
        ("duel_precision", {"attack_state": "active"}),
        ("combat_arena", {"reload": 0.4}),
    ],
)
def test_visible_action_cues(renderer, mode, change):
    game = "base_3d_" + mode
    s = threed.reset(game)
    before, after = renderer.frames("player1/" + game, [s, dict(s, **change)])
    assert np.count_nonzero(before != after) > 100
