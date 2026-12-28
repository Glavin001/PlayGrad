"""Leave a level alone for 8 decisions, in both games: does it move the same? This shows how overlaps at the start are pushed apart. CPU, about 2 minutes.

  PYTHONPATH=.:upstream/Kinetix JAX_PLATFORMS=cpu .venv-kinetix/bin/python -m reference.coast original s OUT_DIR    (also m and l; they can run at the same time)
  PYTHONPATH=. .venv/bin/python -m reference.coast ours s OUT_DIR
  PYTHONPATH=. .venv/bin/python -m reference.coast compare all OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np

from solutions import run


def record(game, size):
    run.CASES, run.cases = 1, lambda: ([(0, 1., 1.)], None)
    out = {}
    for name in sorted(json.loads(Path("locks/inventory.json").read_text())["kinetix"]):
        if name[0] != size:
            continue
        g, rows, live = getattr(run, game)(name), [], np.ones(1, bool)
        for _ in range(9):
            q, v = g.look()
            rows.append(np.hstack([q[0], v[0]]))
            live = live & ~g.step(np.zeros((1, 6)), live)[0]
            if not live[0]:
                break
        out[name] = np.array(rows)
    return out


def main():
    what, size, folder = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if what != "compare":
        np.savez(folder / f"{what}_{size}.npz", **record(what.capitalize(), size))
        return
    rows = []
    for s in "sml":
        a, b = np.load(folder / f"original_{s}.npz"), np.load(folder / f"ours_{s}.npz")
        for name in a.files:
            n = min(len(a[name]), len(b[name]))
            gap = np.abs(a[name][:n] - b[name][:n])[:, [x.id for x in run.Layout(name).bodies if x.moves]]
            rows.append((gap[1, :, 3:5].max(), gap[1, :, 5].max(), gap[-1, :, :2].max(), gap[-1, :, 2].max(), name))
    print("largest gap: speed and spin after 1 decision | position and angle after 8 | level")
    for r in sorted(rows, reverse=True):
        print("%.3f %.2f | %.3f %.3f | %s" % r)


if __name__ == "__main__":
    main()
