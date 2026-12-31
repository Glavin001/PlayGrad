"""Score every dense checkpoint in original, unmodified Kinetix/Jax2D. Batched over checkpoints.

Row 0 of each checkpoint is the canonical noiseless episode used by official_bridge_policy.py. The other
rows add Gaussian action noise, a robustness supplement that is reported separately.
PYTHONPATH=.:upstream/Kinetix .venv-kinetix/bin/python -m reference.stability_score RUN --scene l/h4_cartpole
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from reference.original import load_from_json_file


def load(path, name):
    with np.load(path) as z:
        n = sum(k.startswith(f"{name}/['net']") for k in z.files) // 2
        p = dict(net=[tuple(np.float32(z[f"{name}/['net'][{i}][{j}]"]) for j in range(2)) for i in range(n)],
                 norm=tuple(np.float32(z[f"{name}/['obs_norm'][{i}]"]) for i in range(2)))
    reference = Path(path).parents[1] / "reference.npy"  # centered-inputs runs: fold the shift into the normalizer
    if reference.exists():
        p["norm"] = (p["norm"][0] + np.load(reference), p["norm"][1])
    return p


def act(p, obs, rounded=False):
    """The policy's own command in fp32: normalize, SiLU MLP. rounded: bfloat16 observations.

    Not limited to [-1, 1]. The game limits it, and in training the noise comes before that limit. Until 2026-12-29 this function limited the command
    first, so added noise could only weaken a full command, and noisy scores of policies with commands beyond the limit were too low."""
    if rounded:
        obs = jax.lax.reduce_precision(obs, 8, 7)
    x = jnp.clip((obs - p["norm"][0]) / jnp.sqrt(p["norm"][1] + 1e-8), -10., 10.)
    for w, b in p["net"][:-1]:
        x = jax.nn.silu(x @ w + b)
    w, b = p["net"][-1]
    return x @ w + b


def make(scene, noise, copies, rounded=False, policy=None):
    """policy(p, obs, key) replaces NablaPO's actor. Every method is scored by this one function."""
    level, fixed, params = load_from_json_file(scene)
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)
    key = jax.random.PRNGKey(1)
    obs0, state0 = env.reset(key, params, level)

    def episode(p, sigma, k):
        def body(c, kk):
            obs, state, live = c
            a = act(p, obs, rounded) if policy is None else policy(p, obs, jax.random.fold_in(kk, 1))
            a = a + sigma * jax.random.normal(kk, (6,))
            o, s, r, done, info = env.step(key, state, a, params)
            keep = lambda x, y: jnp.where(live, x, y)  # noqa: E731
            goal = info["GoalR"] if "GoalR" in info else r > .5
            return (keep(o, obs), jax.tree.map(keep, s, state), live & ~done), (jnp.where(live, r, 0.), live,
                                                                               live & done, live & done & goal)
        _, (r, live, end, goal) = jax.lax.scan(body, (obs0, state0, True), jax.random.split(k, params.max_timesteps))
        steps, last = live.sum(), (r * end).sum()
        event = jnp.where(goal.any(), 1, jnp.where(last < -.5, -1, 0))
        return event, steps, r.sum()

    sig = jnp.where(jnp.arange(copies) == 0, 0., noise)
    rows = jax.vmap(episode, (None, 0, 0))
    return jax.jit(jax.vmap(lambda p, k: rows(p, sig, jax.random.split(k, copies)), (0, None)))


def make_starts(scene, n, longest=16, policy=None):
    """Unseen starts: row i first takes 1 to `longest` random commands, the same ones for every policy, then the policy
    plays without noise. Rows that end during those commands are not counted."""
    level, fixed, params = load_from_json_file(scene)
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)
    key = jax.random.PRNGKey(1)
    obs0, state0 = env.reset(key, params, level)
    kl, ka = jax.random.split(jax.random.PRNGKey(20261228))
    lengths = jax.random.randint(kl, (n,), 1, longest + 1)
    opening = jax.random.uniform(ka, (n, longest, 6), minval=-1., maxval=1.)

    def episode(p, length, commands, rounded):
        def body(c, t):
            obs, state, live = c
            a = jnp.where(rounded, act(p, obs, True), act(p, obs)) if policy is None else policy(p, obs, key)
            a = jnp.where(t < length, commands[jnp.minimum(t, longest - 1)], a)
            o, s, r, done, info = env.step(key, state, a, params)
            keep = lambda x, y: jnp.where(live, x, y)  # noqa: E731
            goal = info["GoalR"] if "GoalR" in info else r > .5
            return (keep(o, obs), jax.tree.map(keep, s, state), live & ~done), (live, live & done & goal, live & done & (r < -.5))
        _, (live, goal, hazard) = jax.lax.scan(body, (obs0, state0, True), jnp.arange(params.max_timesteps))
        return live.sum() > length, goal.any(), hazard.any()

    return jax.jit(jax.vmap(jax.vmap(episode, (None, 0, 0, None)), (0, None, None, 0))), lengths, opening


def score_starts(runs, scene, n=256):
    """Last saved EMA policy of each run."""
    fn, lengths, opening = make_starts(scene, n)
    files = [sorted((run / "dense").glob("*.npz"))[-1] for run in runs]
    ps = jax.tree.map(lambda *x: jnp.stack(x), *(load(f, "actor") for f in files))
    valid, goal, hazard = map(np.asarray, fn(ps, lengths, opening, jnp.array(["-rounded-policy-" in r.name for r in runs])))
    return [dict(run=str(run), update=int(f.stem), starts=int(v.sum()), goals=int((g & v).sum()), hazards=int((h & v).sum()))
            for run, f, v, g, h in zip(runs, files, valid, goal, hazard)]


def score(run, scene, fn, noise=.05, copies=17, batch=32, pattern="dense/*.npz"):
    out = {}
    paths = sorted(Path(run).glob(pattern))
    if not paths:
        raise SystemExit(f"{run}: no saved policies to score")
    for name in ("actor", "live"):
        rows = []
        for i in range(0, len(paths), batch):
            part = paths[i:i+batch]
            ps = [load(f, name) for f in part]
            ps += [ps[-1]] * (batch - len(ps))
            e, n, r = map(np.asarray, fn(jax.tree.map(lambda *x: jnp.stack(x), *ps), jax.random.PRNGKey(3)))
            rows += [dict(update=int(f.stem), event=int(e[j, 0]), steps=int(n[j, 0]), score=float(r[j, 0]),
                          noisy_goals=float((e[j, 1:] == 1).mean()), noisy_hazards=float((e[j, 1:] == -1).mean()))
                     for j, f in enumerate(part)]
        out["ema" if name == "actor" else "live"] = rows
    return dict(scene=scene, simulator="Kinetix/Jax2D", noise=noise, copies=copies-1, **out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--scene", required=True)
    p.add_argument("--rounded", action="store_true",
                   help="feed every policy bfloat16 observations and write kinetix-rounded.json")
    p.add_argument("--starts", type=Path, help="score only the last policy of each run on unseen starts, into this file")
    p.add_argument("--n", type=int, default=256, help="number of unseen starts")
    a = p.parse_args()
    if a.starts:
        a.starts.write_text(json.dumps(dict(scene=a.scene, rows=score_starts(a.runs, a.scene, a.n))))
        raise SystemExit
    fns = {}  # one compilation for every run
    for run in a.runs:
        # The rounded-policy arm rounds as part of its policy, so its normal score does too.
        rounded = a.rounded or "-rounded-policy-" in run.name  # arm.json is missing after a timeout
        if rounded not in fns:
            fns[rounded] = make(a.scene, .05, 17, rounded)
        result = dict(score(run, a.scene, fns[rounded]), rounded=rounded)
        (run / ("kinetix-rounded.json" if a.rounded else "kinetix.json")).write_text(json.dumps(result))
        print(run.name, "ema goals", sum(r["event"] == 1 for r in result["ema"]), "of", len(result["ema"]), flush=True)
