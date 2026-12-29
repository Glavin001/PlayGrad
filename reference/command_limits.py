"""Can a setting that limits commands matter on a level? The hand-written winning run in PlayGrad's MuJoCo version, with NablaPO's training noise. CPU, no training.

    PYTHONPATH=. .venv/bin/python -m reference.command_limits GAMES LEVEL...

`full`: what a full command is sent as. NablaPO's targets stop at 1, so noise can only weaken it. `off`: what a thruster that is off is sent as.
"""
import sys
from types import SimpleNamespace

import numpy as np

from playgrad.levels import Level
from solutions.run import Layout, controller


def play(level, layout, code, full, off, seed, noise=.2):
    rng, memory, p, s = np.random.default_rng(seed), {}, SimpleNamespace(**code.PARAMS), level.reset()
    used, slots, t = np.asarray(layout.used) > 0, list(level.slots), 0
    q = np.array([[*b["position"], b["rotation"]] for b in level.bodies], float)
    v = np.zeros_like(q)
    while not (s["terminated"] or s["truncated"]):
        q[slots], v[slots] = np.reshape(s["q"], (-1, 3)), np.reshape(s["v"], (-1, 3))
        u = np.clip(np.asarray(code.act(t, q.copy(), v.copy(), layout, memory, p), float), [-1] * 4 + [0] * 2, 1) * used
        sent = np.where(np.abs(u) > .999, full * np.sign(u), u)
        sent[4:] = np.where(u[4:] <= .001, off, sent[4:])
        s = level.step(s, np.clip((sent + noise * rng.normal(size=6)) * used, -1, 1))
        t += 1
    return s["event"] == 1


if __name__ == "__main__":
    for name in sys.argv[2:]:
        level = Level(name)
        rows = [f"full {f} off {o}: {sum(play(level, Layout(name), controller(name), f, o, i) for i in range(int(sys.argv[1])))}"
                for o in ((0, -1) if level.thrusters else (0,)) for f in (1, 3)]
        print(f"{name:28}", "   ".join(rows), "of", sys.argv[1], flush=True)
