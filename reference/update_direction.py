"""Which way does each learner want to move a command, given the same state, critic and noise? CPU, MuJoCo version, no training.

python -m reference.update_direction ACTOR.npz [FULL.npz] --out OUT.json        (environment .venv)
A NablaPO policy needs FULL.npz, its ckpt/full_*.npz with the critic. A PPO save holds both.

From moments of the hand-written controller's winning run the policy plays one eight-decision window with noise, many times. J is what NablaPO maximizes: the
window's discounted reward plus the critic's value of the last state. The commands played are clip(mean + noise). The question is how J changes when all eight
first-motor commands of the policy move by the same amount d, which is the sum of the eight per-command changes.
  true      the change of the average J per unit of d, from d = +-.25 with the same noise. PPO's trial and error estimates this without bias, for the same J.
  followed  the average slope of J at the commands played, which is what NablaPO follows. A command outside the limits passes on the slope at the limit
            (the bench recipe's clamp_grad = "ste").
  trial     one PPO-type estimate of "true": (J - average) times the noise played. Its error can be compared with that of "followed".
  inside    "followed" without the slopes of commands outside the limits. It differs from "true" only through jumps.
  J(+1)     the average J with d = +1, a big step towards full drive.
Where J jumps, for example because a wheel does or does not touch, no slope shows the jump, so the two can differ. Not NablaEngine's own derivatives: these are
differences of MuJoCo over 0.002. One standard error in brackets.
"""
import argparse
import json
from multiprocessing import Pool
import re

import numpy as np

EPS, STEP, ROUNDS, WINDOW, NAME = 1e-3, .25, 128, 8, "l/h2_car_ramp"
silu = lambda x: x / (1 + np.exp(-np.clip(x, -60, 60)))  # noqa: E731


def mlp(x, layers, f):
    for w, b in layers[:-1]:
        x = f(x @ w + b)
    return x @ layers[-1][0] + layers[-1][1]


def norm(x, mean, var):
    return np.clip((x - mean) / np.sqrt(var + 1e-8), -10, 10)


def layers(z, form):
    n = sum(k.startswith(form[:form.index("[{")]) for k in z) // 2
    return [tuple(z[form.format(i, j)] for j in range(2)) for i in range(n)]


def read(path):
    return {k: np.float64(v) for k, v in np.load(path).items() if k != "__meta__"}


def ppo(z):
    """(policy layers, critic layers) of a PPO save."""
    rest = {re.sub(r"\['params'\]|\['GeneralActorCriticRNN_0'\]", "", k): v for k, v in z.items() if "GeneralActor" in k}
    dense = lambda n: (rest[f"{n}['kernel']"], rest[f"{n}['bias']"])  # noqa: E731
    first = [(z["['params']['Dense_0']['kernel']"], z["['params']['Dense_0']['bias']"])]
    body = [dense(f"['DenseAndActivation_{i}']['Dense_0']") for i in range(10)]
    return first + body[:5] + [dense("['Dense_0']")], first + body[5:] + [dense("['Dense_1']")]


def play_ppo(x, net):
    """Kinetix's network: ReLU after the first layer, which policy and critic share, then tanh."""
    return mlp(np.maximum(x @ net[0][0] + net[0][1], 0), net[1:], np.tanh)


def policy_of(actor):
    z = read(actor)
    if any(k.startswith("actor/") for k in z):
        net = layers(z, "actor/['net'][{}][{}]")
        return lambda x: mlp(norm(x, z["actor/['obs_norm'][0]"], z["actor/['obs_norm'][1]"]), net, silu)
    net = ppo(z)[0]
    return lambda x: play_ppo(x, net)


def critic_of(actor, full):
    if full is None:
        net = ppo(read(actor))[1]
        return lambda x: play_ppo(x, net)[:, 0]
    z = read(full)
    net = layers(z, "critic/[{}][{}]")
    return lambda x: mlp(norm(x, z["cnorm/[0]"], z["cnorm/[1]"]), net, silu)[:, 0]


def world():
    import jax
    from playgrad.levels import Level
    from playgrad.observations import initial_contacts, make_observer
    from playgrad.transfer import demo
    level = Level(NAME)
    look = jax.jit(jax.vmap(make_observer(level, "symbolic_flat"), (0, 0, None)))
    contacts = initial_contacts(level)
    see = lambda states: np.float64(look(np.array([s["q"] for s in states]), np.array([s["v"] for s in states]), contacts))  # noqa: E731
    run = demo(NAME)
    return level, see, [level.reset() | {k: np.asarray(v[t]).tolist() for k, v in run.items()} for t in range(len(run["step"]))]


def probe(job):
    t, actor, full, sigma, gamma = job
    level, see, run = world()
    policy, critic = policy_of(actor), critic_of(actor, full)
    noise = np.random.default_rng(t).normal(size=(ROUNDS, WINDOW, 6)) * sigma  # the same for every shift
    # shift of the mean before the limits apply, shift of the command after they apply
    plans = np.array([(0, 0), (STEP, 0), (-STEP, 0), (0, EPS), (0, -EPS), (1, 0), (-1, 0), (0, EPS), (0, -EPS)], float)
    before, after = np.repeat(plans, ROUNDS, 0).T
    through = np.arange(len(before)) < 7 * ROUNDS  # the last two plans give no slope to a command outside the limits
    n = len(before)
    states, total, live = [run[t]] * n, np.zeros(n), np.ones(n, bool)
    for h in range(WINDOW):
        mean = policy(see(states))
        if h == 0:
            command = float(mean[0, 0])
        a = mean + np.tile(noise[:, h], (len(plans), 1))
        wanted = a[:, 0] + before
        a[:, 0] = np.clip(wanted, -1 + EPS, 1 - EPS) + after * np.where(through, 1, np.abs(wanted) < 1)
        for i in np.flatnonzero(live):
            states[i] = level.step(states[i], a[i])
            total[i] += gamma ** h * states[i]["reward"]
            live[i] = not (states[i]["terminated"] or states[i]["truncated"])
    total += gamma ** WINDOW * live * critic(see(states))
    base, up, down, e_up, e_down, far, back, i_up, i_down = total.reshape(len(plans), ROUNDS)
    score = (base - base.mean()) * noise[:, :, 0].sum(1) / sigma ** 2  # one PPO-type sample
    stat = lambda x: [float(x.mean()), float(x.std(ddof=1) / ROUNDS ** .5)]  # noqa: E731
    return dict(t=t, command=command, J=stat(base), true=stat((up - down) / (2 * STEP)), followed=stat((e_up - e_down) / (2 * EPS)),
                inside=stat((i_up - i_down) / (2 * EPS)), far=stat(far - base), back=stat(back - base), sampled=stat(score))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor")
    p.add_argument("full", nargs="?")
    p.add_argument("--out", required=True)
    p.add_argument("--noise", type=float, default=.8)
    p.add_argument("--gamma", type=float, default=.99)
    p.add_argument("--moments", default="0,75,4", help="first, end, step")
    a = p.parse_args()
    with Pool(4) as pool:
        rows = pool.map(probe, [(t, a.actor, a.full, a.noise, a.gamma) for t in range(*map(int, a.moments.split(',')))], chunksize=1)
    f = lambda x: f"{x[0]:+.3f} ({x[1]:.3f})"  # noqa: E731
    print("  t command | J             | true            | followed        | inside          | trial           | J(+1) - J       | J(-1) - J")
    for r in rows:
        sure = all(abs(r[k][0]) > 2 * r[k][1] for k in ("true", "followed"))
        print(f"{r['t']:3} {r['command']:+.2f}  | {f(r['J'])} | {f(r['true'])} | {f(r['followed'])} | {f(r['inside'])} | {f(r['sampled'])} | {f(r['far'])} | {f(r['back'])}"
              + ("  OPPOSITE" if sure and r["true"][0] * r["followed"][0] < 0 else ""))
    with open(a.out, "w") as f:
        json.dump(dict(actor=a.actor, noise=a.noise, gamma=a.gamma, rows=rows), f)


if __name__ == "__main__":
    main()
