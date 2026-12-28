"""Serial, bounded Player-1 Gym capture for long paired controls and option probes."""

import argparse
import asyncio
import gzip
import json
import random
import re
import time
from pathlib import Path

from playgrad.files import read
from reference.player_matrix import AIM2, CRAFT, DEFAULT, action, extract
from reference.player_matrix import CALL as SHORT_CALL

OUT = Path("reports/player_long")
ROOT = Path("upstream/Player-1/player1/gym")
HORIZON = 64
SCALE = 1.0  # One native reward unit for every continuing game.
ARCADE = "base_2d_arcade_planar"
GAMES = {x["game_id"]: x["variant"] for x in read("locks/inventory.json")["player1"]}


def contract(game):
    source = (ROOT / game / "game.js").read_text()
    controls = re.findall(r"(\w+):\s*Core.controlResponse.ranges.(\w+)", source)
    capabilities = re.search(r"capabilities:\s*\{(.*?)\}", source, re.DOTALL)
    return {
        "variant": GAMES[game],
        "max_difficulty": int(re.search(r"var MAX_DIFFICULTY = (\d+)", source)[1]),
        "native_end": "obstacle_collision"
        if re.search(r"isTerminal:\s*true", source)
        else None,
        "control_scales": dict(controls),
        "domains": {
            k: re.findall(r'"(\w+)"', v)
            for k, v in re.findall(
                r"(\w+):\s*\[([^\]]*)\]", capabilities[1] if capabilities else ""
            )
        },
    }


def cases(game, spec):
    scripted = json.loads(
        gzip.decompress((DEFAULT / (game + ".json.gz")).read_bytes())
    )["episodes"][0]["actions"]
    for i in range(100):
        seed = 42 if not i else 90000 + i
        rng = random.Random(seed)
        if i < 20:
            kind = "scripted"
            commands = [scripted[j % len(scripted)] for j in range(HORIZON)]
        elif i < 28:
            kind = "idle"
            commands = [
                {"type": "game_step_action", "id": "wait", "duration_ms": 200}
            ] * HORIZON
        elif i < 40:
            kind = "repeat"
            commands = [
                action(
                    game,
                    rng.choice(["d", "w", "a", "w d", "s"]),
                    rng.randint(-42, 42),
                    rng.randint(-17, 17),
                    True,
                )
            ] * HORIZON
        else:
            kind = "random"
            commands = []
            for _ in range(HORIZON):
                keys = rng.choice(["w", "w", "w d", "w a", "a", "d", "", "s"])
                if (
                    "arena" in game or "duel" in game or "platform" in game
                ) and rng.random() < 0.12:
                    keys = (keys + " space").strip()
                commands.append(
                    action(
                        game,
                        keys,
                        rng.randint(-220, 220),
                        rng.randint(-170, 170),
                        True,
                        rng.random() < 0.4,
                        rng.random() < 0.1,
                    )
                )
        yield {"seed": seed, "kind": kind, "options": {}, "actions": commands}
    for d in range(2, spec["max_difficulty"] + 1):
        yield {
            "seed": 42,
            "kind": "difficulty",
            "options": {"difficulty": d},
            "actions": [scripted[j % len(scripted)] for j in range(HORIZON)],
        }
    if game == ARCADE:
        for seed in range(100, 132):
            rng = random.Random(seed)
            yield {
                "seed": seed,
                "kind": "hazards",
                "options": {"difficulty": 2},
                "actions": [
                    action(game, rng.choice(["d", "w", "a", "s", "w d", "w a", ""]))
                    for j in range(HORIZON)
                ],
            }
    for key in (
        "domain_appearance_profile",
        "domain_camera_profile",
        "domain_scene_profile",
        "control_response_profile",
    ):
        yield {
            "seed": 42,
            "kind": key,
            "options": {key: "perturbed"},
            "actions": scripted,
        }


# Each decision returns native scalar values. Keep the final state projection
# for a separate end-of-trajectory pose check.
CALL = """async ({seed, actions, size, options}) => {
 const rows=[];
 window.__resumeGame();
 try{
   const reset=await window.gameAPI.reset({seed,autostart:true,...options});
   if(reset?.ok===false)throw Error('reset rejected');
   const initial=await window.gameAPI.getState();
   let final;
   for(const {duration_ms,type,...command} of actions){
      final = await window.gameGymAPI.step(command,{durationMs:duration_ms,source:'agent',render:false,observationSize:size});
      const {state,done,reward}=final;
      const {outcome,reason}=state.terminal||{};
      rows.push([state.gameTimeMs,state.game_state.score,reward,done,reason,outcome]);
      if(done)break;
   }
   return {rows,final:{state:final.state,reward:final.reward,done:final.done},seed:initial.seed,
           difficulty:initial.game_state.environment?.difficulty??initial.debug?.difficulty??null};
 }finally{window.__pauseGame()}
}"""


async def disable_draws_and_verify(page, game, size):
    """Suppress WebGL draws only in this page. No game code or asset changes.

    Some 3D games issue draws on every hit test despite render:false.
    Check every public field in the 32 saved, unsuppressed sequences before
    trusting any scalar data. Never use this optimization for RGB validation.
    """
    if not game.startswith("base_3d_"):
        raise ValueError("the draw-free check is for 3D contexts")
    await page.evaluate("""() => {
        for(const api of [WebGLRenderingContext,WebGL2RenderingContext]){
            for(const k of ["drawArrays","drawElements","drawArraysInstanced","drawElementsInstanced"]){
                if(api.prototype[k]) api.prototype[k] = () => {};
            }
        }
    }""")
    baseline = json.loads(gzip.decompress((DEFAULT / (game + ".json.gz")).read_bytes()))
    for ep in baseline["episodes"]:
        result = await page.evaluate(
            SHORT_CALL, {"seed": ep["seed"], "actions": ep["actions"], "size": size}
        )
        if [extract(game, **row) for row in result] != ep["rows"]:
            raise ValueError(f"draw suppression changed {game} on seed {ep['seed']}")
    print(game, "validated suppressed draws", len(baseline["episodes"]), flush=True)
    return len(baseline["episodes"])


async def capture(game, out, limit, numeric_3d=False, case_factory=cases):
    from player1.gym import GymEnv

    start = time.monotonic()
    episodes = []
    spec = contract(game)
    async with GymEnv(game) as env:
        size = (await env.reset(seed=42)).image.size
        version = env.page.context.browser.version
        verified = 0
        if numeric_3d and game.startswith("base_3d_"):
            verified = await disable_draws_and_verify(env.page, game, size)
        for i, ep in enumerate(case_factory(game, spec)):
            if limit and i >= limit:
                break
            episodes.append(ep)
            if i and i % 25 == 0:
                print(game, i, round(time.monotonic() - start, 2), flush=True)
            try:
                if i and game in (AIM2, CRAFT):
                    await env.page.reload(wait_until="load")
                    await env.page.wait_for_function(
                        "()=>!!window.gameAPI && !!window.gameGymAPI"
                    )
                result = await env.page.evaluate(CALL, {**ep, "size": size})
                ep["rows"] = result["rows"]
                ep["actual_seed"] = result["seed"]
                ep["actual_difficulty"] = result["difficulty"]
                ep["final"] = extract(game, **result["final"])
            except Exception as exc:  # noqa: BLE001 - preserve each failed trial
                ep["error"] = repr(exc)[:400]
                print(game, ep["kind"], ep["seed"], ep["error"], flush=True)
    result = {
        "game": game,
        "spec": spec,
        "browser": version,
        "size": size,
        "episodes": episodes,
        "horizon": HORIZON,
        "scale": SCALE,
    }
    if verified:
        result["suppressed_draws_verified_on"] = verified
    data = json.dumps(
        result, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    (out / (game + ".json.gz")).write_bytes(gzip.compress(data, mtime=0))
    print(
        game,
        len(episodes),
        sum(len(e.get("rows", [])) for e in episodes),
        round(time.monotonic() - start, 2),
        flush=True,
    )


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--game", choices=GAMES, action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--numeric-3d", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for game in args.game or sorted(GAMES):
        if args.resume and (args.out / (game + ".json.gz")).is_file():
            continue
        await capture(game, args.out, args.limit, args.numeric_3d)


if __name__ == "__main__":
    asyncio.run(main())
