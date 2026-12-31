"""From how late in a scripted win can a trained policy finish it? Training physics (PlayGrad's MuJoCo version), CPU, no training.

JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m reference.take_over RUN [--points 12] [--games 10] [--update N]
Plays the level's hand-written controller once from the normal start. At evenly spaced moments the averaged policy of RUN/dense (last save, or --update)
takes over: once without noise, and --games times with the training noise of .8, no pushes. Also printed: how far from the goal the script is there, and
the policy's own game from the normal start. The same for the policy before training, as the reference. A win from a late moment only says little.
The game's limit of 256 decisions counts the scripted part too. reference/demo_points.py does this in original Kinetix.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.levels import Level
from playgrad.observations import initial_contacts, make_observer
from solutions.run import Layout, controller


def bodies(level, s):
    q = np.array([[*b["position"], b["rotation"]] for b in level.bodies], float)
    v = np.zeros_like(q)
    q[list(level.slots)], v[list(level.slots)] = np.reshape(s["q"], (-1, 3)), np.reshape(s["v"], (-1, 3))
    return q, v


def load(f):
    with np.load(f) as z:
        n = sum(k.startswith("actor/['net']") for k in z.files) // 2
        return [[z[f"actor/['net'][{i}][{j}]"] for j in range(2)] for i in range(n)], [z[f"actor/['obs_norm'][{i}]"] for i in range(2)]


def act(p, o):
    net, (mean, var) = p
    x = jnp.clip((o - mean) / jnp.sqrt(var + 1e-8), -10, 10)
    for w, b in net[:-1]:
        x = jax.nn.silu(x @ w + b)
    return x @ net[-1][0] + net[-1][1]


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("run", type=Path)
    a.add_argument("--points", type=int, default=12)
    a.add_argument("--games", type=int, default=10)
    a.add_argument("--update", type=int)
    a = a.parse_args()
    name = json.loads((a.run / "arm.json").read_text())["scene"]
    level, layout, code = Level(name), Layout(name), controller(name)
    see, contacts = make_observer(level, "symbolic_flat"), jnp.asarray(initial_contacts(level))
    policy = jax.jit(lambda p, q, v: act(p, see(q, v, contacts)))
    rng = np.random.default_rng(0)

    def play(p, s, noise=0.):
        near = np.inf
        while not (s["terminated"] or s["truncated"]):
            u = np.asarray(policy(p, jnp.float32(s["q"]), jnp.float32(s["v"])), float)
            s = level.step(s, np.clip(u + noise * rng.standard_normal(u.shape), -1, 1))
            near = min(near, level.distance(np.asarray(s["q"])))
        return s, near

    s, states, memory, p = level.reset(), [], {}, SimpleNamespace(**code.PARAMS)
    while not (s["terminated"] or s["truncated"]):
        states.append(s)
        u = np.clip(np.asarray(code.act(len(states) - 1, *bodies(level, s), layout, memory, p), float), [-1] * 4 + [0] * 2, 1) * layout.used
        s = level.step(s, u.tolist())
    assert s["event"] == 1, "the script does not win in the training physics"
    at = sorted({int(x) for x in np.linspace(0, len(states) - 1, a.points)})
    far = [float(level.distance(np.asarray(x["q"]))) for x in states]
    print(f"{name}: the script wins after {len(states)} decisions, distance to the goal {far[0]:.2f} at the start, at most {max(far):.2f}")
    files = sorted((a.run / "dense").glob("*.npz"))
    last = a.run / f"dense/{a.update:06d}.npz" if a.update else files[-1]
    print("decision                ", *(f"{t:5d}" for t in at))
    print("script's distance       ", *(f"{far[t]:5.2f}" for t in at))
    for f in (files[0], last):
        q = load(f)
        end, near = play(q, states[0])
        alone = {1: "wins", -1: "hits a hazard"}.get(end["event"], "runs out of time")
        print(f"update {f.stem}: alone it {alone} after {end['step']}, nearest {near:.2f}, ends {level.distance(np.asarray(end['q'])):.2f} from the goal")
        print("  takes over, no noise  ", *(f"{'win' if play(q, states[t])[0]['event'] == 1 else '-':>5}" for t in at))
        print(f"  wins of {a.games:2d}, noise .8  ", *(f"{sum(play(q, states[t], .8)[0]['event'] == 1 for _ in range(a.games)):5d}" for t in at), flush=True)


if __name__ == "__main__":
    main()
