"""Record default-camera Player-1 2D aim clicks, holds and bounces."""
import asyncio
import sys
from pathlib import Path

from player1.gym import GymEnv
from playgrad.files import write


async def episode(seed, difficulty):
    async with GymEnv("base_2d_aim") as env:
        obs = await env.reset(seed=seed, options={"difficulty": difficulty})
        rows = []
        action = None
        for cmd in ("miss", "hit", "hold", "hold", "release", None):
            state = obs.info["state"]
            game, metrics = state["game_state"], state["metrics"]
            target = game["entities"][0]
            p = game["player"]
            cursor = [p["cursor_x"], p["cursor_y"]]
            rows.append(dict(action=action, target=target, cursor=cursor, reward=obs.reward,
                             score=game["score"], hits=metrics["targets_collected"],
                             shots=metrics["clicks"], ticks=metrics["step_count"]))
            if not cmd:
                break
            dx, dy, click = 0, 0, 0
            if cmd == "miss":
                dx, dy, click = -500, -500, 1
            if cmd == "hit":
                dx, dy, click = round(target["x"]/1.138), round(target["y"]/.64), 1
            if cmd == "hold":
                click = 2
            action = [dx, dy, click]
            control = dict(type="game_step_action", id="control", duration_ms=200,
                           mouse=dict(mode="relative", dx=dx, dy=dy))
            if click:
                control["mouse_click" if click == 1 else "mouse_hold"] = {"button": "left"}
            obs = await env.step(control)
        return dict(seed=seed, difficulty=difficulty, rows=rows,
                    bays=game["environment"]["target_bays"])


async def main(out):
    write(out / "aim2d.json", [await episode(42, 1), await episode(11, 5)])


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
