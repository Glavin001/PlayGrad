"""Does a training-size step along NablaEngine's slopes raise the real score, jumps included? CPU, from files saved by `reference.engine_probe play`.

    PYTHONPATH=. .venv/bin/python -m reference.slope_use LEVEL FILE.npz

One constant change per command over 8 decisions, played forwards and backwards in MuJoCo. Score is the pay within the 8 decisions, without a critic. An opposite pair, so guessing gives 50%.
"""
import sys

import numpy as np

from playgrad.levels import Level
from reference.engine_probe import WINDOW

STEP = .1


def main(name, file):
    z, level = np.load(file), Level(name)
    base, picks = level.reset(), z["picks"]
    used = np.array([any(j["motor_on"] and not j["is_fixed_joint"] and j["motor_binding"] == c for j in level.joints) if c < 4
                     else any(t["thruster_binding"] == c - 4 for t in level.thrusters) for c in range(6)])

    def pay(t, i, change):
        s = base | dict(q=z["before_q"][t, i].astype(float).tolist(), v=z["before_v"][t, i].astype(float).tolist(),
                        distance=float(z["before_distance"][t, i]), step=int(z["before_step"][t, i]), score=0.)
        for h in range(WINDOW):
            if not (s["terminated"] or s["truncated"]):
                s = level.step(s, z["a"][t + h, i].astype(float) + change)
        return s["score"], s["event"]

    rows, slopes = [], z["slopes"][2].astype(float) * used
    for case in np.sort(np.unique(picks, axis=0, return_index=True)[1]):
        g = slopes[case]
        size = np.sqrt((g[used] ** 2).mean())
        if size:
            (up, a), (down, b) = pay(*picks[case], STEP * g / size), pay(*picks[case], -STEP * g / size)
            rows.append((up - down, 2 * STEP * (g ** 2).sum() / size, a != b))
    real, promised, ending = np.array(rows, float).T
    ratio, big = (real / promised)[ending == 0], np.sort(promised)[::-1]
    print(f"{name:20s} cases {len(rows)}  raises the score {(real > 0).mean():.0%}  real/promised median {np.median(ratio):.2f}, within 2x {((ratio > .5) & (ratio < 2)).mean():.0%}"
          f"  largest/median slope {big[0] / np.median(big):.0f}  other ending {int(ending.sum())}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
