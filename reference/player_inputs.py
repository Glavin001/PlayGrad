"""Capture actual Python GymEnv.step browser behavior for paused input lifecycles."""

import asyncio
import gzip
import json
import sys
from pathlib import Path

from reference.player_matrix import AIM2, CRAFT, extract

SEED = 42
LEFT = {"button": "left"}
RIGHT = {"button": "right"}


def cmd(name="control", ms=200, **fields):
    return {"type": "game_step_action", "duration_ms": ms, "id": name, **fields}


def relative(dx, dy):
    return {"mode": "relative", "dx": dx, "dy": dy}


def absolute(x, y):
    return {"mode": "absolute", "x": x, "y": y}


def commands(game):
    # Consecutive holds followed by a single-tick omission, a tap and a wait.
    # Start the spear duel facing the opponent so release timing affects score.
    xy = (95, 97) if game == "base_3d_duel" else (15, -6)
    keys = [] if game == "base_3d_duel" else ["d"]
    return [
        cmd(key_hold=keys, mouse=relative(*xy), mouse_hold=LEFT),
        cmd(key_hold=keys, mouse_hold=LEFT),
        cmd("wait", 1),
        cmd(ms=25, key_tap=["a", "Spacebar"], mouse=relative(-10, 7), mouse_click=LEFT),
        cmd("wait", 1),
        cmd(ms=50, key_hold=["w"], key_tap=["d"], mouse=relative(-17, 5), mouse_hold=RIGHT),
        cmd(ms=20, key_tap=["d"], mouse_click=RIGHT),
        cmd("wait", 1, mouse=relative(40, -30), mouse_click=LEFT),
        cmd("move_pointer", 20, dx=-32, dy=7),
        cmd("mouse_left", 1, button="left"),
        cmd("key", 50, keys=["KeyD"]),
        cmd("control", 20, key="a", code="KeyW"),
        cmd("wait", 1),
    ]


def absolute_commands(game, initial):
    if game == CRAFT:
        cells = [s for s in initial["game_state"]["entities"] if s["id"].startswith("inventory_")]

        def center(s):
            return absolute(
                (s["x"] + s["width"] / 2) * 1000 / 1280, (s["y"] + s["height"] / 2) * 1000 / 720
            )

        start = center(next(s for s in cells if s.get("stack")))
        end = center(next(s for s in cells if not s.get("stack")))
    else:
        start, end = absolute(250, 410), absolute(750, 590)
    return [
        cmd(ms=20, mouse=start, mouse_hold=LEFT),
        cmd(ms=20, mouse=end, mouse_hold=LEFT),
        cmd("wait", 1),
        cmd(ms=20, mouse=end, mouse_click=RIGHT),
        cmd(ms=20, mouse=start, mouse_click=LEFT),
        cmd("move_pointer_absolute", 1, x=1000, y=0),
        cmd(ms=20, mouse=relative(-25, 10), mouse_click=LEFT),
    ]


INVALID = [
    {"type": "wrong", "id": "wait", "duration_ms": 1},
    cmd(" "),
    cmd(ms=False),
    cmd(ms=0),
    cmd(ms=10001),
    cmd(ms="5"),
    cmd(ms=10, mouse=absolute(1001, 0)),
]


def boundaries(mode):
    if mode == "relative":
        return [
            cmd(ms=1, mouse=relative(1000, -1000), mouse_click=LEFT),
            cmd(ms=1, mouse=relative(-1000, 1000), mouse_hold=LEFT, mouse_click=LEFT),
            cmd(ms=1, mouse_hold=LEFT),
            cmd("wait", 1),
        ]
    return [
        cmd(ms=1, mouse=absolute(0, 1000), mouse_click=LEFT),
        cmd(ms=1, mouse=absolute(1000, 0), mouse_hold=LEFT),
        cmd(ms=200, mouse_hold=LEFT),
        cmd("wait", 1),
        cmd(ms=1, mouse=absolute(500, 500), mouse_hold=LEFT),
        cmd(ms=1, mouse=relative(20, 10), mouse_hold=LEFT),
        cmd("wait", 1),
    ]


async def capture(path, extra=False):
    from player1.gym import GymEnv, list_games
    from playwright.async_api import Error

    revision = next(
        s.split()[1]
        for s in Path("locks/sources.txt").read_text().splitlines()
        if s.startswith("TencentARC/Player-1 ")
    )
    root = {"commit": revision, "seed": SEED, "traces": {}}
    variants = [(game, 854, 480) for game in list_games()] + [
        (game, 640, 360) for game in (AIM2, CRAFT)
    ]
    if extra:
        variants = [(game, 640, 360) for game in (AIM2, "base_3d_aim", CRAFT)]
    for game, w, h in variants:
        async with GymEnv(game, width=w, height=h) as gym:
            for mode in ("relative", "absolute"):
                initial = await gym.reset(seed=SEED)
                root["browser"] = gym.page.context.browser.version
                s = await gym.page.evaluate("gameAPI.getState()")
                geometry = await gym.page.evaluate("gameGymAPI.getVisibleGameGeometry()")
                actions = commands(game) if mode == "relative" else absolute_commands(game, s)
                if extra:
                    actions = boundaries(mode)
                row = {
                    "game": game,
                    "mode": mode,
                    "requested": [w, h],
                    "image": initial.image.size,
                    "geometry": geometry,
                    "rows": [extract(game, s, 0.0, False)],
                    "actions": [],
                }
                root["traces"][f"{game}/{mode}/{w}"] = row
                for action in actions:
                    o = await gym.step(action)
                    state = await gym.page.evaluate("gameAPI.getState()")
                    row["rows"].append(extract(game, state, o.reward, o.terminated))
                    row["actions"].append(action)
                    if o.terminated:
                        break
            if w == 854 or extra:
                await gym.reset(seed=SEED)
                errors = []
                invalid = INVALID
                if extra:
                    invalid = [cmd(mouse=relative(0, -1001)), cmd(mouse=relative(1001, 0))]
                    row["invalid_actions"] = invalid
                for action in invalid:
                    try:
                        await gym.step(action)
                    except (ValueError, RuntimeError, Error) as exc:
                        errors.append(type(exc).__name__)
                    else:
                        errors.append(None)
                row["invalid"] = errors
        print(game, w, len(row["actions"]), flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            gzip.compress(
                json.dumps(root, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(),
                mtime=0,
            )
        )


if __name__ == "__main__":
    asyncio.run(capture(Path(sys.argv[1]), "--boundaries" in sys.argv[2:]))
