"""Additional native gameplay trials with non-default and combined domain options.

Run from a 2 CPU player_matrix.compose.yaml dev container:
PYTHONPATH=/work:/work/upstream/Player-1 .venv-player/bin/python -m reference.player_domains
"""

import asyncio
import random
from pathlib import Path

from reference.player_long import GAMES, capture
from reference.player_matrix import action

OUT = Path("reports/player_domains")
COUNT = 8
HORIZON = 16


def probes(game, spec):
    for i in range(COUNT):
        seed = 86001 + i
        rng = random.Random(seed)
        options = {"domain_scene_profile": "perturbed"}
        if i >= COUNT // 2:
            options.update(
                domain_camera_profile="perturbed",
                domain_appearance_profile="perturbed",
                control_response_profile="perturbed",
                domain_scene_seed=rng.getrandbits(32),
                domain_camera_seed=rng.getrandbits(32),
                domain_appearance_seed=rng.getrandbits(32),
            )
        actions = [
            action(
                game,
                rng.choice(["w", "d", "a w", "s", "w d", ""]),
                rng.randint(-180, 180),
                rng.randint(-150, 150),
                True,
                rng.random() < 0.45,
                rng.random() < 0.15,
            )
            for _ in range(HORIZON)
        ]
        yield {
            "seed": seed,
            "kind": "combined" if len(options) > 1 else "scene",
            "options": options,
            "actions": actions,
        }


async def main():
    OUT.mkdir(exist_ok=True)
    for game in sorted(GAMES):
        await capture(game, OUT, None, numeric_3d=True, case_factory=probes)


if __name__ == "__main__":
    asyncio.run(main())
