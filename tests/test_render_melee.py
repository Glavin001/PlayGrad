"""Paired melee action timing and visible weapon response on real public RGB."""

from hashlib import sha256

import numpy as np

from playgrad.files import read
from playgrad.pixels import Renderer
from scripts.render_duel import summary
from scripts.render_melee import ACTIONS, SEEDS, TASK, check, replay, visible

REPORT = "reports/player-melee/probes.json"


def test_paired_timing_and_weapon_detections():
    data = read(REPORT)
    states = replay()
    assert data["actions"] == list(ACTIONS) and data["seeds"] == list(SEEDS)
    assert set(states) == set(data["records"]) == set(data["rgb"])
    assert len(states) == 120 and not data["failures"]
    for key, state in states.items():
        assert not check(data["records"][key], state)
    for name, group in data["masks"].items():
        assert {row["case"] for row in group["rows"]} == set(states)
        assert group["all"] == summary(group["rows"])
        if name.startswith("full"):
            assert group["all"]["both"] >= 96
    for size in ("low", "full"):
        before = data["response"][size + "_before"]
        current = data["response"][size + "_viewer"]
        assert set(before) == set(current) and len(current) == 54
        assert max(before.values()) == 0 and min(current.values()) >= 4


def test_public_melee_attack_and_dodge_rgb():
    data = read(REPORT)
    states = replay()
    swings = {k: s for k, s in states.items() if s["attack_state"] != "idle"}
    with Renderer() as renderer:
        frames = renderer.frames(TASK, list(states.values()))
        pixels = dict(zip(states, frames, strict=True))
        for key, frame in pixels.items():
            assert sha256(frame.tobytes()).hexdigest() == data["rgb"][key]["low_viewer"]
        idle = renderer.frames(
            TASK, [{**s, "attack_state": "idle", "phase": 0} for s in swings.values()]
        )
        for key, rest in zip(swings, idle, strict=True):
            assert (
                visible(pixels[key], rest)["pixels"]
                == data["response"]["low_viewer"][key]
            )
        dodge = states["42-11"]
        assert dodge["dodge"] > 0
        assert not np.array_equal(
            renderer.frame(TASK, {**dodge, "dodge": 0}), pixels["42-11"]
        )
        hidden = {**dodge, "score": 999, "reward": 12, "seed": 81, "hits": 1}
        np.testing.assert_array_equal(renderer.frame(TASK, hidden), pixels["42-11"])
