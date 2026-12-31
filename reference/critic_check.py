"""Is a critic wrong, or right about a policy that does not win? Training physics (PlayGrad's MuJoCo version), CPU, no training.

JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m reference.critic_check LEVEL WINNER.npz SNAPSHOT.npz... [--games 24] [--every 8] [--noise .8] [--tries]
A critic predicts what the policy it was trained with earns. Its low value on another policy's winning run is only an error if its own policy would
earn more from there. From moments of the winning run (WINNER.npz, a dense/ save, average action) the policy of each SNAPSHOT.npz (ckpt/full_*, newest
weights) plays on with the given action noise, with --tries also with the random pushes of `uncapped-noise-spread-tries`. Its training uses .8 and --tries.
Printed for each moment: what the critic says, what that policy really earned (discounted, mean and standard error), its share of wins, and what the
winner earns from there.
"""
import argparse

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.levels import Level
from playgrad.observations import initial_contacts, make_observer

GAMMA, HOLD = .99, 40


def silu_net(x, net):
    for w, b in net[:-1]:
        x = jax.nn.silu(x @ w + b)
    return x @ net[-1][0] + net[-1][1]


def critic(f):
    with np.load(f) as z:
        n = sum(k.startswith("critic/") for k in z.files) // 2
        net, mean, var = [[z[f"critic/[{i}][{j}]"] for j in range(2)] for i in range(n)], z["cnorm/[0]"], z["cnorm/[1]"]
    return jax.jit(lambda x: silu_net(jnp.clip((x - mean) / jnp.sqrt(var + 1e-8), -10, 10), net)[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("level")
    p.add_argument("winner")
    p.add_argument("snapshots", nargs="+")
    p.add_argument("--games", type=int, default=24)
    p.add_argument("--every", type=int, default=8)
    p.add_argument("--noise", type=float, default=.8)
    p.add_argument("--tries", action="store_true")
    a = p.parse_args()
    level = Level(a.level)
    see, contacts = make_observer(level, "symbolic_flat"), jnp.asarray(initial_contacts(level))
    look = jax.jit(lambda s: see(s[0], s[1], contacts))
    view = lambda s: look((jnp.float32(s["q"]), jnp.float32(s["v"])))  # noqa: E731

    def load(f):
        with np.load(f) as z:
            n = sum(x.startswith("actor/['net']") for x in z.files) // 2
            return ([tuple(z[f"actor/['net'][{i}][{j}]"] for j in range(2)) for i in range(n)], [z[f"actor/['obs_norm'][{i}]"] for i in range(2)])
    act = jax.jit(lambda q, o: silu_net(jnp.clip((o - q[1][0]) / jnp.sqrt(q[1][1] + 1e-8), -10, 10), q[0]))
    rng = np.random.default_rng(0)

    def play(policy, s, noise, tries):
        rewards, block, held = [], None, None
        pushed = tries and rng.random() < .5
        while not (s["terminated"] or s["truncated"]):
            u = np.asarray(act(policy, view(s)), float)
            u = u + noise * rng.standard_normal(u.shape) if noise else u
            if pushed:
                if s["step"] // HOLD != block:
                    block, held = s["step"] // HOLD, rng.uniform(-1, 1, u.shape) if rng.random() < .5 else None
                u = u if held is None else held
            s = level.step(s, np.clip(u, -1, 1))
            rewards.append(s["reward"])
        return s, np.array(rewards)

    winner, states, s = load(a.winner), [], level.reset()
    rewards = []
    while not (s["terminated"] or s["truncated"]):
        states.append(s)
        s = level.step(s, np.clip(np.asarray(act(winner, view(s)), float), -1, 1))
        rewards.append(s["reward"])
    assert s["event"] == 1, "WINNER does not win in the training physics"
    at = range(0, len(states), a.every)
    worth = lambda r: float((r * GAMMA ** np.arange(len(r))).sum())  # noqa: E731
    print("winner: goal after", len(states), "| earns from decisions", list(at), [round(worth(np.array(rewards[t:])), 2) for t in at], flush=True)
    for f in a.snapshots:
        value, policy = critic(f), load(f)
        print(f)
        for t in at:
            got, wins = [], 0
            for _ in range(a.games):
                end, r = play(policy, states[t], a.noise, a.tries)
                got.append(worth(r) + (GAMMA ** len(r) * float(value(view(end))) if end["event"] == 0 else 0.))  # out of time: worth what the critic says, as in training
                wins += end["event"] == 1
            print(f"  decision {t:3d}: critic {float(value(view(states[t]))):+.2f}, its policy earns {np.mean(got):+.2f} ({np.std(got) / a.games ** .5:.2f}), wins {wins} of {a.games}", flush=True)


if __name__ == "__main__":
    main()
