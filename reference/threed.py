"""Export seeded action traces with the unmodified browser in its own process."""

import asyncio
import sys
from pathlib import Path

from player1.gym import GymEnv, list_games

from playgrad.files import write


def commands(name, scoring=False):
    def control(keys="", dx=0, dy=0, shoot=None):
        a = {"type": "game_step_action", "id": "control", "duration_ms": 200}
        if keys:
            a["key_hold"] = list(keys)
        if dx or dy:
            a["mouse"] = {"mode": "relative", "dx": dx, "dy": dy}
        if shoot:
            a["mouse_" + shoot] = {"button": "left"}
        return a

    wait = {"type": "game_step_action", "id": "wait", "duration_ms": 200}
    if scoring:
        return {
            "base_3d_drive": [control("wa"), *[control("w") for _ in range(5)]],
            "base_3d_drive_lane": [control("d"), wait, control("a")],
            "base_3d_movement": [
                control("d", -458),
                control("d"),
                *[control("w") for _ in range(4)],
                control("a"),
                control("a"),
            ],
            "base_3d_navigate_chase": [
                control("w", -103),
                control("w"),
                control("w"),
                control("w"),
            ],
            "base_3d_duel": [control("", 95, 97, "hold"), control(shoot="hold"), wait],
            "base_3d_duel_precision": [
                control("w", 95, 97),
                control("w"),
                control("w", shoot="click"),
            ],
            "base_3d_melee_arena": [
                control("w", -103),
                control("w"),
                control("w", shoot="click"),
            ],
            "base_3d_combat_arena": [
                control("", 184, -97, "click"),
                control("e"),
                wait,
                wait,
                wait,
                wait,
            ],
        }[name]
    if name == "base_3d_drive_lane":
        return [control("d"), control("d"), wait, control("a"), wait]
    if name == "base_3d_drive":
        return [
            control("w"),
            control("wd"),
            control("w"),
            control("wa"),
            control("s"),
            wait,
        ]
    if name in ("base_3d_movement", "base_3d_navigate_chase"):
        return [control("w"), control("wd", 82, -35), control("a"), control("s"), wait]
    return [
        control("w"),
        control("wd", 35, -20, "hold"),
        control("w", shoot="hold"),
        wait,
        control("a", -25, 10, "click"),
        wait,
    ]


async def export(name, seed, scoring=False):
    async with GymEnv(name) as env:
        rows = []
        obs = await env.reset(seed=seed)
        for action in [None, *commands(name, scoring)]:
            if action:
                obs = await env.step(action)
            state = obs.info["state"]
            game = state["game_state"]
            rows.append(
                {
                    "action": action,
                    "seed": seed,
                    "time": state["gameTimeMs"],
                    "score": game["score"],
                    "player": game.get("player"),
                    "entities": game.get("entities"),
                    "metrics": state["metrics"],
                    "environment": game["environment"] if not action else None,
                    "reward": obs.reward,
                    "terminal": obs.terminated,
                }
            )
            if obs.terminated:
                break
        return rows


async def main(names):
    if not names:
        names = sorted(
            g for g in list_games() if g.startswith("base_3d_") and g != "base_3d_aim"
        )
        names.sort(key=lambda g: g not in ("base_3d_movement", "base_3d_drive"))
    for name in names:
        print(name, flush=True)
        write(Path("reports/threed") / (name + ".json"), await export(name, 42))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
