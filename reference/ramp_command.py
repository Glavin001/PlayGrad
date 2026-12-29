"""Car-Ramp: how much hangs on the one command given on the ramp? CPU, MuJoCo version, no training.

python -m reference.ramp_command ACTOR.npz [--noise .2] [--games 24]        (environment .venv)
A policy takes over at moments of the hand-written controller's winning run. On the ramp (car x between its values at decisions 48 and 57, moving towards the
goal) its average first-motor command is replaced by a fixed one. The noise stays, and the physics limits the sum to +-1. "own" replaces nothing.
"""
import argparse
from multiprocessing import Pool

import numpy as np

from reference.update_direction import NAME, policy_of, world

START, LONGEST, COMMANDS = (0, 8, 20, 28, 36, 44, 48, 52), 110, ("own", "-0.8", "1", "2.4")


def play(job):
    from solutions.run import controller
    actor, rule, sigma, games = job
    level, see, run = world()
    policy, car = policy_of(actor), 3 * level.slots[controller(NAME).CAR]
    low, high = sorted((run[48]["q"][car], run[57]["q"][car]))
    states = [run[t] for t in START for _ in range(games)]
    rng, end, live = np.random.default_rng(0), np.zeros(len(states), int), np.ones(len(states), bool)
    for _ in range(LONGEST):
        if not live.any():
            break
        mean, noise = policy(see(states)), sigma * rng.normal(size=(len(states), 6))
        for i in np.flatnonzero(live):
            s = states[i]
            if rule != "own" and low <= s["q"][car] <= high and s["v"][car] < -.5:
                mean[i, 0] = float(rule)
            states[i] = s = level.step(s, mean[i] + noise[i])
            if s["terminated"] or s["truncated"]:
                live[i], end[i] = False, s["event"]
    end = end.reshape(len(START), games)
    return rule, (end == 1).mean(1), (end == -1).mean(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor")
    p.add_argument("--noise", type=float, default=0.)
    p.add_argument("--games", type=int, default=24)
    a = p.parse_args()
    row = lambda x: " ".join(f"{100 * v:4.0f}" for v in x)  # noqa: E731
    print("% of games from decisions", START)
    with Pool(4) as pool:  # nothing may start JAX before this
        for rule, won, lost in pool.imap(play, [(a.actor, r, a.noise, a.games if a.noise else 1) for r in COMMANDS]):
            print(f"ramp command {rule:4} | won {row(won)} | hazard {row(lost)}", flush=True)


if __name__ == "__main__":
    main()
