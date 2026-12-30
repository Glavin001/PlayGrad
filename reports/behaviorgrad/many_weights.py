"""A small check next to item 2c of docs/roadmap.md, not the test itself: how many runs a formula with K unknown weights needs, with and without the gradient.
Seen while building, one training each, at 1 and 5 times the length. It mostly confirms a count, so it is never asked at more.

    python reports/behaviorgrad/many_weights.py [--only best] [--sizes 10 100] [--runs 1 10] [--seed 20]

Explained in docs/research/one-block.md
"""
import argparse

import numpy as np

from behaviorgrad import steps
from behaviorgrad.programs.scores import KINDS, Weights

PRACTISED, TIMES = 5, (1, 5)
WITHOUT = steps.SHOW[:3]
WHO = {"gradient": (steps.SHOW, False), "no gradient": (WITHOUT, False), "finer steps": (WITHOUT, True), "results only": ((), False)}  # what is shown, finer steps?


def errors(kind, K, runs, who, seed):
    """{times the length: average distance on new inputs / standard deviation of the right results}"""
    weights, (show, fine) = Weights(kind, K, seed), WHO[who]
    student, out = steps.teach(weights.program(PRACTISED, fine), weights.draw(np.random.default_rng(seed), PRACTISED, runs), seed, show=show, tell=False), {}
    for t in TIMES:
        x = weights.draw(np.random.default_rng([seed, t]), t * PRACTISED, 100)
        right = weights.right(x)
        out[t] = float(np.abs(np.asarray(student.on(x, weights.program(t * PRACTISED, fine))) - right).mean() / right.std())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", default=["best"], choices=list(KINDS))
    p.add_argument("--sizes", type=int, nargs="+", default=[10, 100])
    p.add_argument("--runs", type=int, nargs="+", default=[1, 5, 10, 50])
    p.add_argument("--seed", type=int, default=20)
    a = p.parse_args()
    print("| Program | K | Student | Runs | " + " | ".join(f"Error at {t} times" for t in TIMES) + " |\n|---|---:|---|---:|" + "---:|" * len(TIMES))
    for kind, K, who, runs in ((k, K, w, r) for k in a.only for K in a.sizes for w in WHO for r in a.runs):
        print(f"| {kind} | {K} | {who} | {runs} | " + " | ".join(f"{v:.2g}" for v in errors(kind, K, runs, who, a.seed).values()) + " |", flush=True)
