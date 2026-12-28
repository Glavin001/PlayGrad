"""Run only under .venv-player with the pinned Gym on PYTHONPATH."""
import asyncio
import sys
import traceback
from pathlib import Path

from player1.gym import GymEnv, list_games
from playgrad.files import read, write


def click(dx, dy):
    return dict(type="game_step_action", id="control", duration_ms=200,
                mouse=dict(mode="relative", dx=dx, dy=dy), mouse_click={"button": "left"})


def craft_click(state, kind):
    game = state["game_state"]
    item = next(e for e in game["entities"] if e["type"] == kind)
    dx = (item["x"] + item["width"]/2 - game["player"]["cursor_x"]) / 1.28
    dy = (item["y"] + item["height"]/2 - game["player"]["cursor_y"]) / .72
    return click(round(dx), round(dy))


async def capture(game, out):
    async with GymEnv(game) as env:
        obs = await env.reset(seed=42)
        frames = []
        commands = {
            "base_3d_aim": ["miss", "hit"],
            "base_2d_ui_crafting": ["output", "book_toggle", "book_entry", "output"],
        }.get(game, ["wait"])
        action = None
        for command in [*commands, None]:
            state = obs.info["state"]
            name = f"frames/{game}-{len(frames)}.png"
            if max(hi-lo for lo, hi in obs.image.getextrema()) < 20:
                raise ValueError(f"blank frame {name}")
            obs.image.save(out / name)
            row = dict(action=action, size=obs.image.size, image=name, reward=obs.reward,
                       terminated=obs.terminated, time=state["gameTimeMs"])
            if game in ("base_3d_aim", "base_2d_ui_crafting"):
                row.update(metrics=state["metrics"], game=state["game_state"])
                print(command, state["debug"]["last_action"], obs.reward)
            frames.append(row)
            if not command:
                break
            if command == "wait":
                action = dict(type="game_step_action", id="wait", duration_ms=200)
            elif command == "miss":
                action = click(0, 0)
            elif command == "hit":
                m = state["metrics"]
                w, h = obs.image.size
                action = click(round(1000*m["target_error_yaw"]/(w*.00196)),
                               round(-1000*m["target_error_pitch"]/(h*.00196)))
            else:
                action = craft_click(state, command)
            obs = await env.step(action)
        return frames


async def main(out):
    (out / "frames").mkdir(exist_ok=True, parents=True)
    assert list_games() == [g["game_id"] for g in read("locks/inventory.json")["player1"]]
    data = {}
    for game in list_games():
        print(game)
        try:
            data[game] = await capture(game, out)
        except Exception as exc:
            traceback.print_exc()
            data[game] = {"error": str(exc)}
        write(out / "player.json", data)
    if any("error" in row for row in data.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
