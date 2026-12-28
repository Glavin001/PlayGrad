"""Browser side of the command replay. Receives only seeds, controls and difficulty."""

import asyncio
import gzip
import json
import sys
import time
from pathlib import Path

from player1.gym import GymEnv

from playgrad.files import read, sha
from reference.player_long import ROOT
from reference.player_matrix import AIM2, CRAFT, extract

CAPTURE = """async ({seed, actions, size, difficulty}) => {
  const frames=[];
  const keep=({state,reward,done})=>frames.push(JSON.parse(JSON.stringify({
    state,reward,done
  })));
  window.__resumeGame();
  try {
    const reset=await window.gameAPI.reset({seed,autostart:true,difficulty});
    if(reset?.ok===false)throw Error('reset rejected');
    keep({state:await window.gameAPI.getState(),reward:0,done:false});
    for(const {duration_ms,type,...action} of actions){
      const result=await window.gameGymAPI.step(action,{
        durationMs:duration_ms,source:'agent',render:false,observationSize:size});
      keep(result);
      if(result.done)break;
    }
  }finally{window.__pauseGame()}
  return frames;
}"""


def project(game, row):
    state = row["state"]
    terminal = state.get("terminal") or {}
    return dict(
        extract(game, **row),
        reason=terminal.get("reason"),
        outcome=terminal.get("outcome"),
    )


async def capture(game, cases, out):
    start = time.monotonic()
    episodes = []
    async with GymEnv(game) as env:
        size = (await env.reset(seed=42)).image.size
        version = env.page.context.browser.version
        # A last cold reset for the first trained case verifies prefix replay.
        repeat = next(case for case in cases if case["mode"] == "trained")
        for index, case in enumerate([*cases, repeat]):
            if index and (game in (AIM2, CRAFT) or index == len(cases)):
                await env.page.reload(wait_until="load")
                await env.page.wait_for_function(
                    "()=>!!window.gameAPI && !!window.gameGymAPI"
                )
            rows = await env.page.evaluate(CAPTURE, {**case, "size": size})
            initial = rows[0]["state"]
            difficulty = (initial["game_state"].get("environment") or {}).get(
                "difficulty", (initial.get("debug") or {}).get("difficulty")
            )
            episodes.append(
                {
                    **case,
                    "actual_difficulty": difficulty,
                    "frames": [project(game, row) for row in rows],
                }
            )
    result = {
        "game": game,
        "browser": version,
        "size": size,
        "game_js_sha256": sha(ROOT / game / "game.js"),
        "repeat": episodes.pop(),
        "episodes": episodes,
    }
    raw = json.dumps(
        result, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    (out / (game + ".json.gz")).write_bytes(gzip.compress(raw, mtime=0))
    print(
        "Player-1",
        game,
        len(episodes),
        "episodes",
        len(raw),
        "bytes",
        round(time.monotonic() - start, 2),
        "s",
        flush=True,
    )


async def main():
    commands, out = map(Path, sys.argv[1:])
    for game, cases in read(commands).items():
        await capture(game, cases, out)


if __name__ == "__main__":
    asyncio.run(main())
