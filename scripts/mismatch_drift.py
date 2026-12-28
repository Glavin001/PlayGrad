"""Does fitting on rounded observations move a policy that is given nothing to learn? CPU only, no simulator.

python -m scripts.mismatch_drift ACTOR.npz EPISODE.npz [EPISODE.npz ...] [--out FILE]
Repeats the released actor regression (8 Adam steps at 6e-4 on targets clipped to the action box) on recorded states with
frozen normalizers. The target is the policy's own action, so the learning signal is zero and an ideal update changes
nothing. `noise` adds a random target step of the released size, 0.1 RMS, as a control for ordinary regression drift.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

ARMS = {  # what the policy acts on, what the regression sees, size of the random target step
    "exact": (False, False, 0.), "rounded copies": (False, True, 0.), "rounded everywhere": (True, True, 0.),
    "exact, noise": (False, False, .1), "rounded copies, noise": (False, True, .1),
    "rounded everywhere, noise": (True, True, .1)}


def bf16(x):
    return jax.lax.reduce_precision(x, 8, 7)


def load(path):
    with np.load(path) as z:
        n = sum(k.startswith("actor/['net']") for k in z.files) // 2
        net = [tuple(jnp.float32(z[f"actor/['net'][{i}][{j}]"]) for j in range(2)) for i in range(n)]
        return net, tuple(jnp.float32(z[f"actor/['obs_norm'][{i}]"]) for i in range(2))


def forward(net, norm, obs):
    x = jnp.clip((obs - norm[0]) / jnp.sqrt(norm[1] + 1e-8), -10., 10.)
    for w, b in net[:-1]:
        x = jax.nn.silu(x @ w + b)
    return x @ net[-1][0] + net[-1][1]


def drift(net, norm, obs, acts_rounded, fits_rounded, step, updates=300, batch=1024, seed=0):
    opt = optax.adam(6e-4, b1=.9, b2=.95)
    acted, fitted = (bf16(obs) if r else obs for r in (acts_rounded, fits_rounded))
    first = forward(net, norm, acted)

    @jax.jit
    def update(carry, key):
        net, st = carry
        a = forward(net, norm, acted)
        k1, k2 = jax.random.split(key)
        target = jnp.clip(jnp.clip(a, -1., 1.) + step * jax.random.normal(k1, a.shape), -1., 1.)

        def reg(c, k):
            net, st = c
            i = jax.random.randint(k, (batch,), 0, len(obs))
            g = jax.grad(lambda q: jnp.mean((forward(q, norm, fitted[i]) - target[i]) ** 2))(net)
            u, st = opt.update(g, st, net)
            return (optax.apply_updates(net, u), st), None
        (net, st), _ = jax.lax.scan(reg, (net, st), jax.random.split(k2, 8))
        b = forward(net, norm, acted)
        rms = lambda x: jnp.sqrt(jnp.mean(x ** 2))  # noqa: E731
        return (net, st), jnp.array([rms(jnp.clip(b, -1, 1) - jnp.clip(first, -1, 1)), jnp.mean(jnp.abs(b) > 1),
                                     rms(forward(net, norm, fitted) - b)])
    _, rows = jax.lax.scan(update, (net, opt.init(net)), jax.random.split(jax.random.PRNGKey(seed), updates))
    return np.asarray(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor", type=Path)
    p.add_argument("episodes", type=Path, nargs="+")
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    net, norm = load(a.actor)
    obs = jnp.float32(np.concatenate([np.load(f)["observations"] for f in a.episodes]))
    marks = [m for m in (1, 10, 30, 100, 300, 1000) if m <= a.updates]
    out = {}
    print(f"{len(obs)} states. Columns after {marks} updates")
    for name, arm in ARMS.items():
        r = drift(net, norm, obs, *arm, updates=a.updates)
        out[name] = dict(action_change=r[:, 0].tolist(), saturated=r[:, 1].tolist(), gap=r[:, 2].tolist())
        print(f"{name:26s} action change", *(f"{r[m-1, 0]:.3f}" for m in marks), " saturated", *(f"{r[m-1, 1]:.2f}" for m in marks),
              " gap", *(f"{r[m-1, 2]:.3f}" for m in marks), flush=True)
    if a.out:
        a.out.write_text(json.dumps(dict(states=len(obs), arms=out)))
