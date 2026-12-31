"""Which of the signals makes the student better? One is switched off at a time, everything else stays the same.

    python reports/behaviorgrad/what_helps.py run  OUT.jsonl [--part 0/4] [--only tax] [--seeds 20]      one line for every training
    python reports/behaviorgrad/what_helps.py show OUT.jsonl                                             the tables

Protocol and results: docs/research/what-helps.md
"""
import argparse
import json
import os
import time

import numpy as np

from behaviorgrad import steps
from behaviorgrad.calculation import compiled
from behaviorgrad.programs.natural import VERSIONS

SEEDS = range(100, 110)
PROGRAMS = ["stock, if", "stretch, if", "neighbours, list", "shortest, if", "tax", "matching", "matrices"]  # one version for each calculation
LONGER = {"stock, if": (18, 30, 60), "stretch, if": (24, 40, 80), "neighbours, list": (24, 40, 80), "shortest, if": (18, 30), "matching": (12, 20), "matrices": (12,)}  # 3, 5 and 10 times the size taught, as far as it can be compiled in seconds
ALL = ("steps", "options", "reads", "slopes")
def without(name): return tuple(s for s in ALL if s != name)


SHOWN = {  # name: (what the student is shown besides the result, the gradient is multiplied by this)
    "everything": (ALL, 1),
    "no gradient": (without("slopes"), 1),
    "wrong gradient": (ALL, -1),
    "no options": (without("options"), 1),
    "no reads": (without("reads"), 1),
    "only the result": ((), 1),
}
TODO = [(who, 50) for who in SHOWN] + [("everything", 10), ("no gradient", 10)]


def one(name, who, runs, seed):
    """Error on 1,000 new inputs, of the size taught and larger. The same steps, network, runs, first weights and number of updates for everybody"""
    make, small, large = VERSIONS[name]
    show, sign = SHOWN[who]
    f, start, values = make(small), time.time(), steps.Steps.values

    def turned(self, x, *more, **named):
        gives, slopes, *rest = values(self, x, *more, **named)
        return gives, sign * slopes, *rest
    steps.Steps.values = turned
    try:
        t = steps.teach(f, compiled(f).draw(np.random.default_rng(seed), runs), seed, show, simple=False)  # only networks
    finally:
        steps.Steps.values = values
    off, wide = t.error(seed=seed)
    row = dict(name=name, who=who, runs=runs, seed=seed, small=off / wide, large=None)
    if large:
        off, wide = t.error(make(large))
        row["large"] = off / wide
    for n in LONGER.get(name, ()):
        off, wide = t.error(make(n), tests=200)
        row[f"{n / small:g} times"] = off / wide
    return row | dict(seconds=round(time.time() - start, 1))


def show(rows):
    for runs in (50, 10):
        who = [w for w, n in TODO if n == runs]
        for key, said in ("small", "Error on new inputs"), ("large", "Error on inputs 1.5 times as long as taught"), *((f"{n} times", f"Error on inputs {n} times as long as taught") for n in (3, 5, 10)):
            print(f"\n**{said}, {runs} runs**\n\n| Program | " + " | ".join(who) + " |\n|---|" + "---:|" * len(who))
            for name in PROGRAMS:
                cells = []
                for w in who:
                    v = [r[key] for r in rows if (r["name"], r["who"], r["runs"]) == (name, w, runs) and r.get(key) is not None]
                    cells.append(f"{sum(v) / len(v):.4f} ({min(v):.4f} to {max(v):.4f})" if v else "")
                if any(cells):
                    print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["run", "show"])
    p.add_argument("file")
    p.add_argument("--part", default="0/1")
    p.add_argument("--only", nargs="*")
    p.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    a = p.parse_args()
    if a.what == "show":
        show([json.loads(line) for line in open(a.file)])
    else:
        k, n = map(int, a.part.split("/"))
        todo = [(name, who, runs, seed) for who, runs in TODO for seed in a.seeds for name in PROGRAMS if not a.only or name in a.only]
        done = {(r["name"], r["who"], r["runs"], r["seed"]) for r in map(json.loads, open(a.file))} if os.path.exists(a.file) else set()  # goes on where it stopped
        for job in (j for j in todo[k::n] if j not in done):
            with open(a.file, "a") as out:
                print(json.dumps(one(*job)), file=out)
