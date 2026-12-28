"""Replay, RNG and event checks for the additional host-side 2D ports."""

import json
import pytest

from playgrad import twod
from playgrad.files import read
from scripts.check_twod import check


@pytest.mark.parametrize("game", twod.IDS)
@pytest.mark.parametrize("folder,seed", [("twod", 42), ("twod-13", 13)])
def test_chromium_trace(game, folder, seed):
    rows = read(f"reports/{folder}/" + game.removeprefix("base_2d_") + ".json")
    result = check(game, rows)
    assert result["seed"] == seed
    assert result["steps"] == (16 if game == "base_2d_platform" else 18)
    if seed == 42:
        assert result["score"] > 0


@pytest.mark.parametrize("game", twod.IDS)
def test_fork_after_serialization(game):
    s = twod.step(game, twod.reset(game, 42), {"key_hold": ["d"]})
    saved = json.dumps(s)
    left = twod.step(game, s, {"key_hold": ["a"]})
    right = twod.step(game, s, {"key_hold": ["d"]})
    assert left["player"] != right["player"]
    assert left == twod.step(game, json.loads(saved), {"key_hold": ["a"]})
    assert s == json.loads(saved)
    assert left["ticks"] == 24


def test_arcade_obstacle_collision():
    game = twod.ARCADE
    s = twod.reset(game)
    s["entities"] = [twod.rect("obstacle", 530, 280, 40, 40, speed=6)]
    s = twod.step(game, s, {})
    assert s["terminated"] and s["reason"] == "obstacle_collision"
    assert s["ticks"] == 1
    with pytest.raises(ValueError):
        twod.step(game, s, {})


@pytest.mark.parametrize(
    ("name", "keys"),
    [
        ("drive_lane_collect", ["d", "d", "a", "", "", "", "a"]),
        ("arcade_planar", ["d"] * 3),
        ("platform", ["d"] * 5),
        ("drive_planar_wasd", ["a w", "a", "a", "a"]),
    ],
)
def test_default_seed_scores(name, keys):
    game = "base_2d_" + name
    s = twod.reset(game)
    for k in keys:
        s = twod.step(game, s, {"key_hold": k.split()})
    assert s["score"] >= 1


def test_arena_occlusion_and_respawn():
    game = "base_2d_aim_arena"
    s = twod.reset(game)
    shot = {"mouse_click": {"button": "left"}}
    assert twod.step(game, s, shot)["score"] == 0
    result = twod.step(game, s, dict(shot, mouse=dict(dx=-390, dy=85, mode="relative")))
    assert result["score"] == 1 and result["serial"] == 6
    assert len(result["enemies"]) == 5
