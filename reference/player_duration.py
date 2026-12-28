"""Capture paused step timing from the pinned Python Gym API in Chromium."""

import asyncio
import gzip
import json
import sys
from pathlib import Path

from reference.player_matrix import action, extract

DURATIONS = (1, 20, 20, 25, 75, 125, 208.75, 200, 10000)
SEED = 42


def commands(game):
    for i, ms in enumerate(DURATIONS):
        if i in (2, 5, 8):
            cmd = {"type": "game_step_action", "id": "wait"}
        else:
            cmd = action(
                game, "d" if i < 4 else "w", 37, -11, click=i == 4, hold=i in (0, 1)
            )
        yield {**cmd, "duration_ms": ms}


async def capture(dest):
    from player1.gym import GymEnv, list_games

    source = Path("locks/sources.txt").read_text().splitlines()
    data = {
        "commit": next(
            s.split()[1] for s in source if s.startswith("TencentARC/Player-1 ")
        ),
        "seed": SEED,
        "games": {},
    }
    for game in list_games():
        async with GymEnv(game) as gym:
            o = await gym.reset(seed=SEED)
            data["browser"] = gym.page.context.browser.version
            actions, rows = (
                [],
                [
                    extract(
                        game, await gym.page.evaluate("gameAPI.getState()"), 0, False
                    )
                ],
            )
            for cmd in commands(game):
                o = await gym.step(cmd)
                actions.append(cmd)
                rows.append(
                    extract(
                        game,
                        await gym.page.evaluate("gameAPI.getState()"),
                        o.reward,
                        o.terminated,
                    )
                )
                if o.terminated:
                    break
            data["games"][game] = {"actions": actions, "rows": rows}
            print(game, [round(r["time"], 3) for r in rows], flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(
        gzip.compress(
            json.dumps(
                data, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode(),
            mtime=0,
        )
    )


if __name__ == "__main__":
    asyncio.run(capture(Path(sys.argv[1])))
