"""Does the trained critic know which command is good, and does the policy give it? Original Kinetix, CPU, no training.

python -m reference.command_values LEVEL ACTOR.npz FULL.npz [T,T,...]          (environment .venv-kinetix)
ACTOR.npz is a dense/ save of a run, FULL.npz its ckpt/full_*.npz, which holds the critic. The level's hand-written controller plays its winning run. From some of its
states one constant command on motor 0 is held for eight decisions, the learner's window. The score is what the learner maximizes: the discounted reward of these
decisions plus the critic's value of the state after them. Network and constants are those of the bench recipe: SiLU, epsilon 1e-8, discount .99.
"""
import sys
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from reference.record_solutions import game, look
from reference.stability_score import load
from solutions.run import Layout, controller

GAMMA, WINDOW = .99, 8


def critic(path):
    with np.load(path) as z:
        n = sum(k.startswith("critic/") for k in z.files) // 2
        net, mean, var = [[np.float32(z[f"critic/[{i}][{j}]"]) for j in range(2)] for i in range(n)], np.float32(z["cnorm/[0]"]), np.float32(z["cnorm/[1]"])

    def value(x):
        x = np.clip((np.asarray(x) - mean) / np.sqrt(var + 1e-8), -10, 10)
        for w, b in net[:-1]:
            x = x @ w + b
            x = x / (1 + np.exp(-np.clip(x, -60, 60)))
        return float((x @ net[-1][0] + net[-1][1])[0])
    return value


def main(name, actor, full, times="0,10,23,31,38,43,47"):
    layout, code, value, weights = Layout(name), controller(name), critic(full), load(actor, "actor")
    (obs, state), step, net = game(name)

    def play(command, obs, state, decisions):
        states, total = [], 0.
        for i in range(decisions):
            states.append((obs, state))
            u = np.clip(np.asarray(command(i, state, obs), float), [-1] * 4 + [0] * 2, 1) * layout.used
            obs, state, r, done, _ = step(state, jnp.float32(u))
            total += GAMMA ** i * float(r)
            if done:
                return states, total
        return states, total + GAMMA ** decisions * value(obs)

    p, memory = SimpleNamespace(**code.PARAMS), {}
    run, _ = play(lambda t, s, o: code.act(t, *look(s), layout, memory, p), obs, state, 256)
    policy = lambda i, s, o: net(weights, o)  # noqa: E731
    print("critic at the normal start", round(value(obs), 3))
    for t in map(int, times.split(",")):
        now = float(np.clip(policy(0, None, run[t][0])[0], -1, 1))
        scores = {str(u): play(lambda *_: [u, 0, 0, 0, 0, 0], *run[t], WINDOW)[1] for u in np.linspace(-1, 1, 9)} | {"policy": play(policy, *run[t], WINDOW)[1]}
        print(f"decision {t:3}, policy commands {now:+.2f} | " + " ".join(f"{k}:{v:+.3f}" for k, v in scores.items()), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
