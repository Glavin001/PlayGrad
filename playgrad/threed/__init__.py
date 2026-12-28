"""Independent 3D transitions for Player-1's default scenes.

Rule constants and algorithms adapted from pinned Player-1-Gym, MIT.
See notices/Player-1.txt. No browser calls from this package.
"""

from copy import deepcopy

from playgrad.player_clock import command_ticks

from . import chase, combat, drive, duel, lane, movement
from .core import RNG, controls

GAMES = {
    "base_3d_combat_arena": combat,
    "base_3d_duel": duel,
    "base_3d_duel_precision": duel,
    "base_3d_melee_arena": duel,
    "base_3d_drive": drive,
    "base_3d_movement": movement,
    "base_3d_drive_lane": lane,
    "base_3d_navigate_chase": chase,
}
IDS = tuple(GAMES)


def reset(id, seed=42, difficulty=1):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("expected uint32 seed")
    state = {
        "game": id,
        "seed": seed,
        "ticks": 0,
        "residue": 0,
        "score": 0,
        "reward": 0.0,
        "terminated": False,
        "truncated": False,
    }
    if difficulty != 1:
        state["difficulty"] = difficulty
    rng = RNG(seed or 0x6D2B79F5)
    GAMES[id].reset(state, rng)
    state["rng"] = rng.state
    return state


def step(id, state, action):
    if state["game"] != id or state["terminated"] or state["truncated"]:
        raise ValueError("reset the selected task")
    ticks = command_ticks(action)
    s = deepcopy(state)
    # Retain the field for older snapshots. Native paused steps never carry it.
    s["residue"] = 0
    rng = RNG(s["rng"])
    gain = s.get("control_response", {}).get("look_gain_scale", 1)
    GAMES[id].advance(s, controls(action, gain), ticks, rng)
    s.update(
        rng=rng.state, ticks=s["ticks"] + ticks, reward=s["score"] - state["score"]
    )
    return s
