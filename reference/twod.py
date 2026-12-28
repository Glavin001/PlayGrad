"""Original browser data for independent comparison of the additional 2D tasks."""

import argparse
import asyncio
import json
from pathlib import Path
from player1.gym import GymEnv


def script(game):
    keys = ["d", "d", "a", "", "", "", "a", "a", "w", "d", "d", "", "s", "s", "d", "w", "w", ""]
    if game == "platform":
        keys = ["d"] * 5 + ["d space"] + ["d"] * 6 + ["d space", "d", "d", "d"]
    if game == "arcade_planar":
        keys[2] = "d"
    if game == "drive_planar_wasd":
        keys[:4] = ["a w", "a", "a", "a"]
    for i, k in enumerate(keys):
        a = dict(type="game_step_action", id="control", duration_ms=200, key_hold=k.split())
        if game.endswith("arena"):
            a.update(
                mouse=dict(mode="relative", dx=-390 if i == 0 else 45, dy=85 if i == 0 else 5),
                mouse_click={"button": "left"},
            )
        yield a


def frame(obs, action):
    state = obs.info["state"]
    game = state["game_state"]

    def actor(entry):
        keys = ("type", "x", "y", "angle", "active", "passed", "cleared", "vx", "vy")
        return {k: entry[k] for k in keys if k in entry}

    return dict(
        action=action,
        ticks=state["metrics"].get("step_count"),
        player=actor(game["player"]),
        entities=[actor(e) for e in game.get("entities", [])],
        score=game.get("score", 0),
        reward=obs.reward,
        terminated=obs.terminated,
    )


async def main(out, names, seed):
    for name in names or (
        "drive_lane_collect",
        "arcade_planar",
        "aim_arena",
        "platform",
        "drive_planar_wasd",
    ):
        game = "base_2d_" + name
        async with GymEnv(game) as env:
            obs = await env.reset(seed=seed)
            rows = [frame(obs, None)]
            rows[0]["seed"] = seed
            for action in script(name):
                obs = await env.step(action)
                rows.append(frame(obs, action))
                if obs.terminated:
                    break
            lines = [json.dumps(r, allow_nan=False, separators=(",", ":")) for r in rows]
            (out / f"{name}.json").write_text("[\n" + ",\n".join(lines) + "\n]\n")
            print(game, len(rows), rows[-1]["score"], rows[-1]["terminated"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(main(args.out, args.names, args.seed))
