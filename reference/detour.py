"""Does the distance reward lead to the goal? Plays each level's stored winning commands in original Kinetix and follows the distance that the reward pays for.

python -m reference.detour OUT.json [s, m or l]     (CPU, no training; environment: .venv-kinetix)
start: distance at the start. away: the most that the distance grows above its smallest value so far, on the way to the win. decisions: length of the win.
A stored win is one way to win, not the shortest, so "away" is what that way needed. A small value shows that a direct way exists. A large one does not show that none does.
"""
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from reference.level_check import LIMIT, Original


def main(out, sizes="sml"):
    wins = {n: r["commands"] for n, r in json.loads(Path("docs/level-check.json").read_text()).items() if r["commands"]}
    sim, plays, rows = Original(), {}, {}
    for name, commands in wins.items():
        if name[0] not in sizes:
            continue
        group, data, _ = sim.level(name)
        if group not in plays:
            step = sim.stepper(group)
            plays[group] = jax.jit(lambda s, c, d, step=step: jax.lax.scan(lambda s, a: (lambda r: (r[0], (r[0].last_distance[0], r[1][0], r[2][0])))(step(s, a[None], d)), s, c)[1])
        full = np.zeros((LIMIT, 6), np.float32)
        full[:len(commands)] = commands
        d, done, won = map(np.asarray, plays[group](sim.start(data, 1), jnp.asarray(full), data))
        end = int(done.argmax())
        if not (done.any() and won[end]):  # a win that depends on the last bits of the arithmetic, which this program orders differently
            print(name, "NOT REPEATED, left out", flush=True)
            continue
        d = d[:end]  # Kinetix clears the distance on the last decision
        rows[name] = dict(decisions=end + 1, start=float(d[0]), away=float((d - np.minimum.accumulate(d)).max()))
        print(name, rows[name], flush=True)
    Path(out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
