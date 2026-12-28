"""Serial Chromium state captures from pinned Player-1 Gym, without step screenshots."""

import argparse
import asyncio
import gzip
import json
import random
import time
from pathlib import Path

from playgrad.files import read

DEFAULT = Path("reports/player_matrix")
AIM2 = "base_2d_aim"
AIM3 = "base_3d_aim"
CRAFT = "base_2d_ui_crafting"
MODES = (
    ["scripted"]
    + ["idle"] * 4
    + ["repeat"] * 5
    + ["edge"] * 4
    + ["adverse"] * 5
    + ["mixed"] * 5
    + ["random"] * 8
)
SEEDS = [
    42,
    1,
    13,
    67,
    907,
    31,
    614,
    9,
    87,
    617,
    0,
    65535,
    2**31 - 1,
    2**32 - 1,
    *range(701, 719),
]


def action(game, keys="", dx=0, dy=0, click=False, hold=False, right=False):
    cmd = {"type": "game_step_action", "duration_ms": 200, "id": "control"}
    if keys and game not in (AIM2, AIM3, CRAFT):
        cmd["key_hold"] = keys.split()
    if game in (
        AIM2,
        AIM3,
        CRAFT,
        "base_2d_aim_arena",
        "base_3d_movement",
        "base_3d_navigate_chase",
    ) or any(g in game for g in ("duel", "combat", "melee")):
        cmd["mouse"] = {"mode": "relative", "dx": dx, "dy": dy}
        if click or hold:
            cmd["mouse_hold" if hold and game != CRAFT else "mouse_click"] = {
                "button": "right" if right and game == CRAFT else "left"
            }
    if len(cmd) == 3:
        cmd["id"] = "wait"
    return cmd


def script(game):
    if game in (CRAFT, AIM3):
        return [row["action"] for row in read("fixtures/player.json")[game][1:]]
    if game == AIM2:
        return [
            action(game, "", x, y, k == 1, k == 2)
            for x, y, k in [
                row["action"] for row in read("fixtures/aim2d.json")[0]["rows"][1:]
            ]
        ]
    if game.startswith("base_3d_"):
        from reference.threed import commands

        return commands(game, True)
    from reference.twod import script as twod

    return list(twod(game.removeprefix("base_2d_")))


def commands(game, kind, seed):
    if kind == "scripted":
        return script(game)
    rng = random.Random(seed)
    result = []
    for i in range(5):
        dx, dy = (1000, -1000) if i % 2 else (-1000, 1000)
        if kind == "idle":
            cmd = {"type": "game_step_action", "id": "wait", "duration_ms": 200}
        elif kind == "repeat":
            cmd = action(
                game, ["d", "a", "w", "s", "w d"][SEEDS.index(seed) - 5], 41, -23, True
            )
        elif kind == "edge":
            cmd = action(game, "a" if i % 2 else "d", dx, dy, True, right=bool(i % 2))
        elif kind == "adverse":
            cmd = action(
                game,
                ["w s", "a d", "s a", "s d", "w s a d"][i],
                dx // 2,
                dy // 2,
                hold=i < 3,
            )
        elif kind == "mixed":
            cmd = action(
                game,
                ["d", "w", "a", "w d", "s"][i],
                127 - i * 52,
                44 - i * 27,
                i == 4,
                i < 2,
            )
            if i == 2 and ("duel" in game or "arena" in game or "platform" in game):
                cmd["key_hold"].append("space")
        else:
            cmd = action(
                game,
                rng.choice(["s", "d", "a", "w", "w d", "s a", "", "w a"]),
                rng.randint(-300, 300),
                rng.randint(-200, 200),
                rng.random() < 0.6,
                rng.random() < 0.2,
                rng.random() < 0.25,
            )
        result.append(cmd)
    return result


def extract(game, state, reward, done):
    g = state["game_state"]
    m = state["metrics"]
    player = g["player"]
    row = {
        "time": state["gameTimeMs"],
        "score": g["score"],
        "reward": reward,
        "terminated": done,
        "seed": state["seed"],
    }
    if game == AIM2:
        row.update(
            cursor=[player["cursor_x"], player["cursor_y"]],
            target=g["entities"][0],
            hits=m["targets_collected"],
            shots=m["clicks"],
        )
    elif game == AIM3:
        target = next(e for e in g["entities"] if e["id"] == "target")
        row.update(
            view=[player["yaw"], player["pitch"]],
            target=[target["yaw"], target["pitch"]],
            distance=target["distance"],
            hits=m["hits"],
            shots=m["shots"],
        )
    elif game == CRAFT:
        row.update(
            request=m["requested_item"],
            mode=m["interface_mode"],
            pointer=[player["cursor_x"], player["cursor_y"]],
            invalid=m["invalid_actions"],
            completed=m["targets_completed"],
            book_open=m["recipe_book_open"],
            cursor_count=m["cursor_count"],
            round=m["round_index"],
            stacks={e["id"]: e["stack"] for e in g["entities"] if e.get("stack")},
        )
    else:
        fields = (
            "x",
            "y",
            "z",
            "angle",
            "yaw",
            "pitch",
            "camera_pitch",
            "vx",
            "vy",
            "grounded",
            "magazine_ammo",
            "reserve_ammo",
            "attack_state",
            "charge_progress_ms",
        )
        row["player"] = {k: v for k, v in player.items() if k in fields}
        if game.startswith("base_3d_"):
            kinds = ("enemy", "target", "checkpoint", "coin", "goal")
            fields = (
                "id",
                "x",
                "z",
                "health",
                "heading",
                "combat_state",
                "locomotion_state",
                "archetype",
                "shots_fired",
                "attacks",
                "hits",
                "direction_changes",
                "lane",
            )
            row["entities"] = []
            for e in g["entities"]:
                if (
                    e["type"] not in kinds
                    or e["type"] == "checkpoint"
                    and not e.get("active")
                ):
                    continue
                entry = {k: v for k, v in e.items() if k in fields}
                if e["type"] in ("enemy", "checkpoint"):
                    entry["y"] = e["y"]
                row["entities"].append(entry)
        else:
            kinds = (
                "enemy",
                "obstacle",
                "coin",
                "gap",
                "flag",
                "spike",
                "platform",
                "checkpoint",
            )
            fields = ("type", "x", "y", "active", "passed", "cleared", "vx", "vy")
            row["entities"] = sorted(
                [
                    {k: v for k, v in e.items() if k in fields}
                    for e in g["entities"]
                    if e["type"] in kinds
                ],
                key=lambda e: e["type"],
            )
    return row


# Mirror the runtime action executor's relative-input path. Disable drawing
# after each decision. Observations here are numeric public-state payloads.
CALL = """async ({seed, actions, size}) => {
  const frames=[];
  window.__resumeGame();
  try{
    const reset=await window.gameAPI.reset({seed,autostart:true});
    if(reset?.ok===false)throw Error('reset rejected');
    const copy=result=>JSON.parse(JSON.stringify(result));
    frames.push(copy({state:await window.gameAPI.getState(),reward:0,done:false}));
    for(const {duration_ms,type,...action} of actions){
      const {state,reward,done}=await window.gameGymAPI.step(action,{
        durationMs:duration_ms,source:'agent',render:false,observationSize:size});
      frames.push(copy({state,reward,done}));
      if(done)break;
    }
  }finally{window.__pauseGame()}
  return frames;
}"""


async def capture(game, out, limit):
    from player1.gym import GymEnv

    start = time.monotonic()
    episodes = []
    async with GymEnv(game) as env:
        obs = await env.reset(seed=42)
        size = obs.image.size
        for i, (kind, seed) in enumerate(zip(MODES[:limit], SEEDS[:limit])):
            actions = commands(game, kind, seed)
            record = {"kind": kind, "seed": seed, "actions": actions, "rows": []}
            episodes.append(record)
            try:
                if i and game in (AIM2, CRAFT):
                    # Both pages preserve their previous pointer on an in-place reset.
                    await env.page.reload(wait_until="load")
                    await env.page.wait_for_function(
                        "()=>!!window.gameAPI && !!window.gameGymAPI"
                    )
                frames = await env.page.evaluate(
                    CALL, {"seed": seed, "actions": actions, "size": size}
                )
                record["rows"] = [extract(game, **frame) for frame in frames]
            except Exception as exc:  # noqa: BLE001 - retain a failing seed and continue
                record["error"] = repr(exc)[:600]
                print(game, seed, record["error"], flush=True)
    payload = {"game": game, "size": size, "episodes": episodes}
    blob = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    (out / (game + ".json.gz")).write_bytes(gzip.compress(blob, mtime=0))
    print(
        game, len(episodes), len(blob), round(time.monotonic() - start, 2), flush=True
    )


async def main():
    from player1.gym import list_games

    parser = argparse.ArgumentParser()
    parser.add_argument("--game", choices=list_games(), action="append")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--limit", type=int, default=32)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for game in args.game or list_games():
        await capture(game, args.out, args.limit)


if __name__ == "__main__":
    asyncio.run(main())
