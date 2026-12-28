"""Check every 3D transition against Chromium, and fork without hidden RNG."""

import json
import math

import pytest

from playgrad import threed
from playgrad.threed.drive import drive_delta
from scripts.check_threed import compare


@pytest.mark.parametrize("game", threed.IDS)
@pytest.mark.parametrize("case,seed", [("", 42), ("scoring", 42), ("seed13", 13)])
def test_chromium(game, case, seed):
    result = compare(game, case)
    assert result["seed"] == seed and result["steps"] >= 3
    assert max(result["errors"].values()) < 1e-5
    if case == "scoring":
        assert result["final_score"] >= 1


@pytest.mark.parametrize("game", threed.IDS)
def test_json_branch(game):
    state = threed.step(game, threed.reset(game, 12345), {"duration_ms": 125})
    snapshot = json.dumps(state, allow_nan=False)
    a = {"key_hold": ["w", "a"], "duration_ms": 75}
    left = threed.step(game, state, a)
    right = threed.step(game, state, {"key_hold": ["w", "d"], "duration_ms": 75})
    assert left != right
    assert json.loads(snapshot) == state
    assert threed.step(game, json.loads(snapshot), a) == left
    assert left["ticks"] == 12 and left["residue"] == 0


def test_drive_gradient():
    import jax
    import jax.numpy as jnp

    def f(steer):
        return drive_delta(1.0, 0.2, 0.3, steer, 0.8, 0.0, jnp)[1]

    grad = float(jax.grad(f)(0.23))
    finite = float(f(0.24) - f(0.22)) / 0.02
    assert grad > 0
    assert grad == pytest.approx(finite, abs=3e-6)


def test_spear_charge_and_interruption():
    game = "base_3d_duel"
    state = threed.reset(game)
    hold = {
        "mouse_hold": {"button": "left"},
        "mouse": {"dx": 95, "dy": 97},
        "duration_ms": 400,
    }
    full = threed.step(game, state, hold)
    assert threed.step(game, full, {})["score"] == 1
    partial = threed.step(game, state, dict(hold, duration_ms=380))
    assert threed.step(game, partial, {})["score"] == 0
    assert threed.step(game, full, {"key_tap": ["space"]})["score"] == 0


def test_patrol_shot_respawn_jump_and_reload():
    game = "base_3d_combat_arena"
    state = threed.reset(game)
    shot = {"mouse_click": {"button": "left"}, "mouse": {"dx": 184, "dy": -97}}
    state = threed.step(game, state, shot)
    assert state["score"] == 1 and not state["enemies"]
    state = threed.step(game, state, {"key_tap": ["space", "e"]})
    assert state["y"] > 0 and state["reload"] and state["magazine_ammo"] == 29
    state = threed.step(game, state, {"duration_ms": 1000})
    assert state["grounded"] and state["reserve_ammo"] == 89
    assert state["magazine_ammo"] == 30 and state["enemies"][0]["id"] == "enemy_2"


@pytest.mark.parametrize("game", ["base_3d_duel_precision", "base_3d_melee_arena"])
def test_sword_strike_and_recovery(game):
    state = threed.reset(game)
    enemy = state["enemies"][0]
    enemy.update(
        x=state["x"] + math.cos(state["yaw"]), z=state["z"] + math.sin(state["yaw"])
    )
    attack = {"mouse_click": {"button": "left"}, "duration_ms": 100}
    state = threed.step(game, state, attack)
    assert state["reward"] == 1 and state["attack_state"] == "recovery"
    assert threed.step(game, state, attack)["reward"] == 0


@pytest.mark.parametrize(
    "game",
    [
        "base_3d_drive",
        "base_3d_drive_lane",
        "base_3d_movement",
        "base_3d_navigate_chase",
    ],
)
def test_contact_score(game):
    s = threed.reset(game)
    if "checkpoint" in s:
        s["x"], s["y"] = [(a + b) / 2 for a, b in zip(*s["checkpoint"])]
    elif "coins" in s:
        s["x"], s["z"] = s["coins"][0]["x"], s["coins"][0]["z"]
    elif "target" in s:
        s["target"] = [s["x"], s["z"]]
    else:
        s["goal"] = [s["x"], s["z"]]
    t = threed.step(game, s, {"duration_ms": 17})
    assert t["score"] == t["reward"] == 1
