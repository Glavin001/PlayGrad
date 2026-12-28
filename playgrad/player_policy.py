"""State features, legal command masks and deployment for Player-1 PPO."""

import itertools
from functools import lru_cache
from math import atan2, cos, hypot, sin
from pathlib import Path

import numpy as np

from playgrad import craft, inference
from playgrad.files import read
from playgrad.player_controls import CHANNELS

TASKS = tuple(sorted("player1/" + name for name in CHANNELS))


def NAME(game):
    return "player1/base_" + game


AIM, GALLERY, BOOK, ARENA = map(
    NAME, ("3d_aim", "2d_aim", "2d_ui_crafting", "2d_aim_arena")
)
LANES = {NAME("2d_drive_lane_collect"), NAME("3d_drive_lane")}
PLATFORM, GUN, SPEAR = map(NAME, ("2d_platform", "3d_combat_arena", "3d_duel"))
DUELS = {SPEAR, NAME("3d_duel_precision"), NAME("3d_melee_arena")}
LOOK = DUELS | {
    GUN,
    AIM,
    GALLERY,
    ARENA,
    NAME("3d_movement"),
    NAME("3d_navigate_chase"),
}
DIRECTIONS = ("", "a", "d", "w", "s", "w a", "w d", "s a", "s d")
POINTER = (0, -45, 45, -100, 100, -200, 200, -400, 400, -800, 800)
# Move, jump/dodge, sprint/reload, trigger, relative x/y, and UI click.
SIZES = (len(DIRECTIONS), 2, 2, 3, len(POINTER), len(POINTER), 1 + 2 * 65)
OFFSETS = np.cumsum([0, *SIZES])
WIDTH = 64


def choices(task, state):
    if task not in TASKS:
        raise ValueError(task)
    movement = (
        1
        if task in (AIM, GALLERY, BOOK)
        else 3
        if task in LANES or task == PLATFORM
        else 9
    )
    jump = task in DUELS or task in (PLATFORM, GUN)
    special = task == PLATFORM or (
        task == GUN
        and state["magazine_ammo"] < 30
        and state["reserve_ammo"] > 0
        and not state["reload"]
    )
    buttons = (
        3 if task in (GALLERY, ARENA, GUN) or task in DUELS else 2 if task == AIM else 1
    )
    pointer = len(POINTER) if task in LOOK else 1
    slots = list(craft.regions(state)) if task == BOOK else []
    counts = (
        movement,
        1 + int(jump),
        1 + int(special),
        buttons,
        pointer,
        pointer,
        1 + 2 * len(slots),
    )
    mask = np.zeros(sum(SIZES), bool)
    for start, limit, n in zip(OFFSETS[:-1], SIZES, counts, strict=True):
        if n > limit:
            raise ValueError("control vocabulary overflow")
        mask[start : start + n] = True
    if task == SPEAR:
        mask[OFFSETS[3] + 1] = (
            False  # A sustained hold followed by release performs a thrust.
        )
    return mask, slots


def command(task, state, indices):
    mask, slots = choices(task, state)
    indices = np.asarray(indices)
    if (
        indices.shape != (len(SIZES),)
        or indices.dtype.kind not in "iu"
        or np.any(indices < 0)
        or np.any(indices >= SIZES)
    ):
        raise ValueError("invalid action categories")
    if not mask[OFFSETS[:-1] + indices].all():
        raise ValueError("masked command")
    move, jump, special, trigger, ix, iy, slot = map(int, indices)
    keys = DIRECTIONS[move].split()
    if jump:
        keys.append("space")
    if special:
        keys.append("shift" if task == PLATFORM else "e")
    a = {"type": "game_step_action", "duration_ms": 200}
    if keys:
        a["key_hold"] = keys
    if task in LOOK and (ix or iy):
        a["mouse"] = {"mode": "relative", "dx": POINTER[ix], "dy": POINTER[iy]}
    if trigger:
        a["mouse_click" if trigger == 1 else "mouse_hold"] = {"button": "left"}
    if slot:
        pos, right = divmod(slot - 1, 2)
        _, _, x, y, w = slots[pos]
        u, v = state["pointer"]
        zoom = state.get("zoom", 1.0)
        a["mouse"] = {
            "mode": "relative",
            "dx": round(1000 * (x + w / 2 - u) * zoom / 1280),
            "dy": round(1000 * (y + w / 2 - v) * zoom / 720),
        }
        a["mouse_click"] = {"button": "right" if right else "left"}
    a["id"] = "control" if len(a) > 2 else "wait"
    return a


def encode(task, s):
    """Fixed state contract. No seeds, solver workspace, future samples or reward."""
    x = np.zeros(WIDTH, np.float32)
    x[TASKS.index(task)] = 1
    if task == GALLERY:
        values = [
            *(np.subtract(s["target"], s["cursor"]) / [1138, 640]),
            s["radius"] / 48,
            *s["velocity"],
        ]
    elif task == AIM:
        dx, dy = np.subtract(s["target"], s["view"])
        values = [atan2(sin(dx), cos(dx)), dy, s["distance"] / 8]
    elif task == BOOK:
        # Symbolic public request and the visible recipe titles. No correct-slot label.
        names = (
            list(craft.RECIPES)
            + list(craft.FURNACE)
            + ["equip_" + k for k in craft.EQUIP]
        )

        def number(name):
            return (names.index(name) + 1) / len(names) if name in names else 0.0

        values = [
            s["grid_size"] / 3,
            bool(s["cursor"]),
            bool(s["output"]),
            s["book_open"],
            s["pointer"][0] / 1280,
            s["pointer"][1] / 720,
            number(s["request"]),
        ]
        if s["book_open"]:
            values.extend(number(v) for v in craft._visible(s))
    elif "/base_2d" in task:
        p = s["player"]
        u, v = p["x"], p["y"]
        values = [
            u / 1600,
            v / 720,
            p.get("vx", 0) / 500,
            p.get("vy", 0) / 500,
            p.get("on_ground", False),
        ]
        if task == ARENA:
            values.extend([s["cursor"][0] / 1138, s["cursor"][1] / 640])
        for kind in ("coin", "enemy", "gap", "spike", "obstacle", "checkpoint"):
            nearby = [
                e
                for e in s["entities"]
                if e["type"] == kind
                and not e.get("collected")
                and not e.get("cleared")
                and e.get("active", True)
            ]
            if nearby:
                e = min(nearby, key=lambda o: hypot(o["x"] - u, o["y"] - v))
                values.extend(
                    [
                        1,
                        (e["x"] - u) / 500,
                        (e["y"] - v) / 500,
                        e.get("vx", 0) / 500,
                        e.get("vy", 0) / 500,
                    ]
                )
            else:
                values.extend([0] * 5)
    else:
        yaw = s.get("yaw", s.get("angle", 0))
        values = [
            sin(yaw),
            cos(yaw),
            s.get("pitch", 0),
            s.get("vx", 0) / 10,
            s.get("vy", 0) / 10,
            s.get("charge", 0) / 0.4,
            s.get("dodge_cooldown", 0),
            s.get("magazine_ammo", 0) / 30,
            s.get("reserve_ammo", 0) / 90,
            s.get("reload", 0),
            s.get("grounded", False),
        ]
        u, v = s["x"], s.get("z", s.get("y", 0))
        if "checkpoint" in s:
            points = [np.mean(s["checkpoint"], axis=0)]
        elif "goal" in s:
            points = [s["goal"]]
        elif "target" in s:
            points = [s["target"]]
        else:
            points = [(e["x"], e["z"]) for e in s.get("coins", s.get("enemies", []))]
        for a, b in sorted(points, key=lambda pt: hypot(pt[0] - u, pt[1] - v))[:4]:
            values.extend([1, (a - u) / 10, (b - v) / 10])
    if len(values) > WIDTH - len(TASKS) or not np.isfinite(values).all():
        raise ValueError("invalid Player-1 policy input")
    x[len(TASKS) : len(TASKS) + len(values)] = values
    return x


def select(logits, mask, rng=None):
    logits = np.asarray(logits)
    if not np.isfinite(logits).all():
        raise FloatingPointError("invalid policy output")
    if rng is not None:
        logits = logits + rng.gumbel(size=logits.shape)
    legal = np.where(mask, logits, -np.inf)
    return np.stack(
        [legal[..., lo:hi].argmax(-1) for lo, hi in itertools.pairwise(OFFSETS)],
        axis=-1,
    ).astype(np.int32)


@lru_cache(maxsize=8)
def _load(run, update):
    spec = read(run / "policy_spec.json")
    if spec["sizes"] != list(SIZES) or spec["tasks"] != list(TASKS):
        raise ValueError("incompatible action vocabulary")
    return inference.load(run, update, raw=True), spec["training_tasks"]


def action(run, task, state, update=8):
    if state["terminated"] or state["truncated"]:
        raise RuntimeError("reset the completed episode")
    fn, tasks = _load(Path(run).resolve(), update)
    if task not in tasks:
        raise ValueError("task absent from this training panel")
    return command(
        task, state, select(fn(encode(task, state)), choices(task, state)[0])
    )
