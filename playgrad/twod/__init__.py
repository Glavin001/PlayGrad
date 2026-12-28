"""Player-1 default, unperturbed 2D rule ports (notices/Player-1.txt).

Serialized state contains every dynamic variable, including the gameplay
stream. Layout rectangles in layout.json were exported from the default
cross_dock and twin_hangars floor definitions, with outer walls included.
"""

from copy import deepcopy
from functools import lru_cache
import importlib
import json
import math
from pathlib import Path

from playgrad.craft import Stream
from playgrad.player_clock import command_ticks

LANE = "base_2d_drive_lane_collect"
ARCADE = "base_2d_arcade_planar"
IDS = (LANE, ARCADE, "base_2d_aim_arena", "base_2d_platform", "base_2d_drive_planar_wasd")
LAYOUTS = json.loads(Path(__file__).with_name("layout.json").read_text())


def rect(kind, x, y, w, h, **extra):
    return dict(type=kind, x=x, y=y, width=w, height=h, **extra)


def reset(id, seed=42, difficulty=1):
    if id not in IDS:
        raise ValueError(id)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("expected uint32 seed")
    s = dict(
        game=id,
        rng=(seed & 0xFFFFFFFF) or 0x6D2B79F5,
        ticks=0,
        entities=[],
        score=0,
        reward=0,
        terminated=False,
        truncated=False,
        reason=None,
    )
    if difficulty != 1:
        s["difficulty"] = difficulty
    if id == LANE:
        s.update(player=rect("car", 541, 520, 56, 96), last=-18, missed=0)
    elif id == ARCADE:
        s.update(
            player=rect("player", 529, 280, 80, 80),
            obstacle_probability=0.05 * (difficulty - 1),
            regions=deepcopy(LAYOUTS[0]["regions"]),
        )
    else:
        rng = Stream(s["rng"])
        _game(id).setup(s, rng)
        s["rng"] = rng.state
    return s


def _game(id):
    return importlib.import_module("." + id.removeprefix("base_2d_"), __name__)


def step(id, state, action):
    if id not in IDS or state["game"] != id or state["terminated"] or state["truncated"]:
        raise ValueError("reset before stepping")
    ticks = command_ticks(action)
    s = deepcopy(state)
    rng = Stream(s["rng"])
    keys = {x.lower().removeprefix("key") for k in ("key_hold", "key_tap") for x in action.get(k, [])}
    dx = bool(keys & {"d", "arrowright"}) - bool(keys & {"a", "arrowleft"})
    dy = bool(keys & {"s", "arrowdown"}) - bool(keys & {"w", "arrowup"})
    if id in (LANE, ARCADE):
        tick = _lane if id == LANE else _arcade
        magnitude = max(1, math.hypot(dx, dy)) if id == ARCADE else 1
        for _ in range(ticks):
            tick(s, rng, dx / magnitude, dy / magnitude)
            s["ticks"] += 1
            if s["terminated"]:
                break
    else:
        _game(id).advance(s, rng, dx, dy, keys, action, ticks)
    s["reward"] = s["score"] - state["score"]
    s["rng"] = rng.state
    return s


def _lane(s, rng, dx, dy):
    car, coins = s["player"], s["entities"]
    scales = s.get("control_response", {})
    car["x"] = x = max(369, min(713, car["x"] + dx * 500 / 60 * scales.get("move_scale", 1)))
    difficulty = s.get("difficulty", 1)
    if rng.random() < 0.08 * difficulty and s["ticks"] - s["last"] >= 18 and len(coins) < 5:
        lane = int(rng.random() * 4)
        same = [c for c in coins if c["lane"] == lane]
        if len(same) < 3 and all(abs(c["y"] + 34) > 74.8 for c in same):
            coins.append(rect("coin", 402 + 100 * lane, -34, 34, 34, lane=lane))
            s["last"] = s["ticks"]
    s["entities"] = []
    for c in coins:
        c["y"] += math.floor(8 * (0.85 + 0.15 * difficulty) + 0.5) * scales.get("drive_scale", 1)
        if c["y"] > 640:
            s["missed"] += 1
        elif x - 34 < c["x"] < x + 56 and 486 < c["y"] < 616:
            s["score"] += 1
        else:
            s["entities"].append(c)


@lru_cache(maxsize=128)
def _floor(key):
    if not key:
        return LAYOUTS[0]
    from playgrad.player_layouts import floor
    return floor(*key)


def setup_arcade(s, key, player):
    s["floor_key"] = list(key)
    s["regions"] = deepcopy(_floor(key)["regions"])
    if key[1]:
        for _ in range(32):
            x, y = int(player.random()*1059), int(player.random()*561)
            if _fits(x, y, 80, key):
                s["player"].update(x=x, y=y)
                break


def _fits(x, y, size, key=()):
    right, bottom = x + size, y + size
    layout = _floor(key)
    return all(
        any(l <= u <= r and t <= v <= b for l, t, r, b in layout["regions"])
        for u in (x, right)
        for v in (y, bottom)
    ) and not any(
        # The connected layout tests each corner with a 1e-6 clearance.
        x < r + 1e-6 and right > l - 1e-6 and y < b + 1e-6 and bottom > t - 1e-6
        for l, t, r, b in layout["walls"]
    )


@lru_cache
def _segments(y, key=()):
    segments = []
    for x in range(0, 1099, 2):
        if _fits(x, y, 40, key):
            if not segments or segments[-1][1] != x - 2:
                segments.append([x, x])
            else:
                segments[-1][1] = x
    return [pair for pair in segments if pair[1] - pair[0] > 80]


def _arcade(s, rng, dx, dy):
    key = tuple(s.get("floor_key", ()))
    p = s["player"]
    speed = 6 * s.get("control_response", {}).get("move_scale", 1)
    if _fits(p["x"] + speed * dx, p["y"], 80, key):
        p["x"] += speed * dx
    if _fits(p["x"], p["y"] + speed * dy, 80, key):
        p["y"] += speed * dy
    coins, obstacles = [], []
    for e in s["entities"]:
        if e["type"] == "coin":
            coins.append(e)
        else:
            e["x"] += e["speed"]
            if _fits(e["x"], e["y"], 40, key):
                obstacles.append(e)

    def pickup(x, y):
        return p["x"] - 40 <= x <= p["x"] + 80 and p["y"] - 40 <= y <= p["y"] + 80

    def empty(y):
        return all(e["y"] != y for e in coins + obstacles)

    if len(coins) < 3:
        rng.random()  # probability 1 still advances the stream
        for _ in range(16):
            y = 20 + 80 * int(8 * rng.random())
            if empty(y):
                low = max(40, math.floor(p["x"] - 240))
                high = min(1098, math.ceil(p["x"] + 320))
                x = low + int((high - low) * rng.random())
                if not pickup(x, y) and _fits(x, y, 40, key):
                    coins.append(rect("coin", x, y, 40, 40))
                    break
    if len(obstacles) < 3 and s["obstacle_probability"] and rng.random() < s["obstacle_probability"]:
        left = rng.random() >= 0.5
        y = 20 + 80 * int(8 * rng.random())
        if empty(y) and (segments := _segments(y, key)):
            x = segments[int(rng.random() * len(segments))][0 if left else 1]
            if not pickup(x, y):
                obstacles.append(rect("obstacle", x, y, 40, 40, speed=6 if left else -6))
    # The native forward splice skips the immediate successor of a pickup.
    for group in (coins, obstacles):
        for i, e in enumerate(group):
            if pickup(e["x"], e["y"]):
                group.pop(i)
                if group is coins:
                    s["score"] += 1
                else:
                    s.update(terminated=True, reason="obstacle_collision")
    s["entities"] = coins + obstacles
