"""Moving lane paint, coin timing and public RGB regressions."""

from hashlib import sha256

import numpy as np

from playgrad.files import read
from playgrad.pixels import Renderer
from scripts.render_duel import summary
from scripts.render_lane import ACTIONS, SEEDS, TASK, check, overlap, replay

REPORT = "reports/player-lane/probes.json"


def test_lane_sequence_and_visibility():
    data = read(REPORT)
    states = replay()
    assert data["actions"] == list(ACTIONS) and data["seeds"] == list(SEEDS)
    assert set(states) == set(data["records"]) == set(data["rgb"])
    assert len(states) == 84
    assert any(s["score"] > 0 for s in states.values())
    assert any(s["missed"] > 0 for s in states.values())
    for key, state in states.items():
        assert check(data["records"][key], state)
    for name, group in data["masks"].items():
        assert {row["case"] for row in group["rows"]} == set(states)
        assert group["all"] == summary(group["rows"])
        assert group["pooled_iou"] == sum(
            r["intersection"] for r in group["rows"]
        ) / sum(r["union"] for r in group["rows"])
        if name.endswith("_viewer"):
            assert (
                group["pooled_iou"]
                > data["masks"][name.replace("_viewer", "_before")]["pooled_iou"]
            )
            result = group["all"]
            assert not result["disagreements"]
            assert result["both"] == (75 if "coin" in name else 84)
            assert result["p95"] <= 0.01
            assert (
                result["p95"]
                < data["masks"][name.replace("_viewer", "_before")]["all"]["p95"]
            )


def test_mask_overlap_uses_native_grid_and_counts_misses():
    target = np.array([[True, False], [True, True]])
    larger = np.repeat(np.repeat(target, 2, axis=1), 2, axis=0)
    assert overlap(target, larger) == {"intersection": 3, "union": 3}
    assert overlap(target, ~target) == {"intersection": 0, "union": 4}
    assert overlap(target, np.zeros_like(larger)) == {"intersection": 0, "union": 3}


def test_lane_public_renderer_and_steering():
    data = read(REPORT)
    states = replay()
    with Renderer() as renderer:
        pixels = dict(
            zip(states, renderer.frames(TASK, list(states.values())), strict=True)
        )
        for key, frame in pixels.items():
            assert sha256(frame.tobytes()).hexdigest() == data["rgb"][key]["low_viewer"]
        turn = states["42-10"]
        assert turn["steer"] > 0
        assert not np.array_equal(
            pixels["42-10"], renderer.frame(TASK, {**turn, "steer": 0})
        )
        hidden = {**turn, "score": 999, "reward": -99, "missed": 234, "rng": -80}
        np.testing.assert_array_equal(pixels["42-10"], renderer.frame(TASK, hidden))
