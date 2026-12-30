"""Item 6 of docs/roadmap.md: is a student that is taught every step better than one that sees only the results?

    python reports/behaviorgrad/natural.py run OURS.jsonl                         ours, 50 runs of the program
    python reports/behaviorgrad/alone.py   run ALONE.jsonl [--part 0/4]           results alone, 50 and 5,000 runs
    python reports/behaviorgrad/alone.py   show OURS.jsonl ALONE.jsonl            the tables

Protocol and results: docs/research/results-alone.md
"""
import argparse
import collections
import json
import time

import behaviorgrad as bg
from behaviorgrad.programs.natural import VERSIONS

SEEDS = range(100, 110)
TAUGHT = {"50": (50, 4000), "5000 short": (5000, 4000), "5000 long": (5000, 400_000)}  # runs of the program, updates. 4,000 is the default
TENTH, EASY, OF_TEN, OF_ALL = .1, .05, 9, 13  # the marks: share of the error, what counts as an easy program, trainings, versions for the second mark


def calculation(name): return name.split(",")[0]


def calculations():
    """{name: program}. All versions of a calculation have the same inputs and results, so who sees only these cannot tell them apart"""
    out = {}
    for name, (make, small, _) in VERSIONS.items():
        out.setdefault(calculation(name), make(small))
    return out


def one(name, f, how, seed):
    runs, updates = TAUGHT[how]
    start = time.time()
    r = bg.teach(f, budget=runs, seed=seed, guide="true", updates=updates)
    return dict(name=name, how=how, seed=seed, error=r.error / r.spread, seconds=round(time.time() - start, 1))


def marks(ours, few, many):
    """Does one training meet the first and the second mark?"""
    return ours <= few * TENTH or few <= EASY and ours <= few, ours < many


def show(ours, alone):
    own = {(r["name"], r["seed"]): r for r in ours}
    other = {(r["name"], r["how"], r["seed"]): r for r in alone}
    met, taken = collections.Counter(), []
    def cell(v): return f"{sum(v) / len(v):.4f} ({min(v):.4f} to {max(v):.4f})"
    print("| Version | Ours, 50 runs | Results alone, 50 runs | Mark 1 | Results alone, 5,000 runs | Mark 2 |\n|---|---|---|---|---|---|")
    for name in VERSIONS:
        k = calculation(name)
        a = [own[name, s]["small"] for s in SEEDS]
        few = [other[k, "50", s]["error"] for s in SEEDS]
        many = [min(other[k, h, s]["error"] for h in ("5000 short", "5000 long")) for s in SEEDS]
        good = [sum(v) for v in zip(*(marks(*v) for v in zip(a, few, many)))]
        met.update(i for i in (0, 1) if good[i] >= OF_TEN)
        said = [f"{g} of {len(a)}" + " **misses**" * (g < OF_TEN) for g in good]
        print(f"| {name} | {cell(a)} | {cell(few)} | {said[0]} | {cell(many)} | {said[1]} |")
        taken.append((name, *(sum(v) / len(v) for v in ([own[name, s]["seconds"] for s in SEEDS], *([other[k, h, s]["seconds"] for s in SEEDS] for h in TAUGHT)))))
    print(f"\nMark 1: {met[0]} of {len(VERSIONS)} versions, all are needed. Mark 2: {met[1]} of {len(VERSIONS)}, {OF_ALL} are needed.\n")
    print("| Seconds for one training | Ours | Results alone, 50 runs | 5,000 runs, short | 5,000 runs, long |\n|---|---|---|---|---|")
    for name, *v in taken:
        print(f"| {name} | " + " | ".join(f"{x:.0f}" for x in v) + " |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["run", "show"])
    p.add_argument("files", nargs="+")
    p.add_argument("--part", default="0/1")
    p.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    a = p.parse_args()
    if a.what == "show":
        show(*([json.loads(line) for line in open(f)] for f in a.files))
    else:
        k, n = map(int, a.part.split("/"))
        todo = [(name, f, how, seed) for seed in a.seeds for name, f in calculations().items() for how in TAUGHT]
        for job in todo[k::n]:
            with open(a.files[0], "a") as out:
                print(json.dumps(one(*job)), file=out)
