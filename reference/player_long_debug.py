"""Regenerate a single default trajectory with all intermediate player/entity fields."""

import argparse
import asyncio
import gzip
import json
from pathlib import Path

from playgrad.files import write
from reference.player_long import GAMES, OUT
from reference.player_matrix import CALL, extract


async def main():
    from player1.gym import GymEnv

    parser = argparse.ArgumentParser()
    parser.add_argument("game", choices=GAMES)
    parser.add_argument("seed", nargs="+", type=int)
    parser.add_argument("--out", type=Path, default=Path("runs/player_debug"))
    args = parser.parse_args()
    name = args.game
    stored = json.loads(gzip.decompress((OUT / (name + ".json.gz")).read_bytes()))
    for seed in args.seed:
        ep = next(
            case
            for case in stored["episodes"]
            if case["seed"] == seed and not case["options"]
        )
        async with GymEnv(name) as env:
            size = (await env.reset(seed=seed)).image.size
            result = await env.page.evaluate(
                CALL, {"seed": seed, "actions": ep["actions"], "size": size}
            )
            rows = [extract(name, **row) for row in result]
            write(args.out / (name + "-" + str(seed) + ".json"), dict(ep, rows=rows))


if __name__ == "__main__":
    asyncio.run(main())
