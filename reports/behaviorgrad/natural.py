"""Items 1 and 2 of docs/roadmap.md: does a student learn a program equally well however the author writes it, and is it right on larger inputs?

    python reports/behaviorgrad/natural.py run  OUT.jsonl [--part 0/4] [--only "stock, if"]      trains and adds one line for every training
    python reports/behaviorgrad/natural.py show OUT.jsonl                                       the table

Protocol and results: docs/research/natural.md
"""
import argparse
import collections
import json
import time

import behaviorgrad as bg
from behaviorgrad.programs import matching, planning, product, roads, tables
from behaviorgrad.programs.natural import VERSIONS

SEEDS, RUNS = range(100, 110), 50
SMALL, LARGE, OF_TEN = .02, .05, 9  # item 1, item 2, trainings that have to meet them
EXISTING = {  # written with bg.table and friends. They must not get worse
    "best_stretch": (tables.best_stretch, lambda: tables.stretches(15)), "no_neighbours": (tables.no_neighbours, lambda: tables.picks(15)), "project": (tables.project, lambda: tables.plans(12, tables.MORE_NEEDS)),
    "matrix_chain": (tables.matrix_chain, lambda: tables.chains(7)), "align": (matching.align, lambda: matching.rows(8)), "shortest": (roads.shortest, lambda: roads.ways(10)),
    "income_tax": (tables.income_tax, None), "route": (planning.route, None), "trip": (roads.trip, None), "product": (product.product, None), "reserve": (planning.reserve, None)}


def programs():
    """{name: (program, the same one for larger inputs or None)}"""
    out = {name: (make(small), (lambda make=make, large=large: make(large)) if large else None) for name, (make, small, large) in VERSIONS.items()}
    return out | EXISTING


def one(name, f, larger, seed):
    start, row = time.time(), dict(name=name, seed=seed, small=None, large=None, teacher=None, stopped=None)
    try:
        r = bg.teach(f, budget=RUNS, seed=seed)
        row.update(small=r.error / r.spread, teacher=r.teacher)
        if larger and r.steps:  # another student has a fixed number of inputs and cannot take more
            off, spread = r.steps.error(larger())
            row["large"] = off / spread
    except Exception as e:
        row["stopped"] = f"{type(e).__name__}: {e}"
    return row | dict(sized=bool(larger), seconds=round(time.time() - start, 1))


def show(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["name"]].append(r)

    def cell(rows, key, most):
        v = [r[key] for r in rows]
        if all(x is None for x in v):
            return "none"
        good, there = sum(x is not None and x <= most for x in v), [x for x in v if x is not None]
        return f"{sum(there) / len(there):.4f} ({min(there):.4f} to {max(there):.4f}), {good} of {len(v)}" + " **misses**" * (good < OF_TEN)
    print(f"| Program | Error, at most {SMALL} | Error on larger inputs, at most {LARGE} | Taught by |\n|---|---|---|---|")
    for name in programs():
        if v := by.get(name):
            how = "; ".join(sorted({r["teacher"] or r["stopped"].split(".")[0][:90] for r in v}))
            print(f"| {name} | {cell(v, 'small', SMALL)} | {cell(v, 'large', LARGE) if v[0]['sized'] else 'no size'} | {how} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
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
        todo = [(name, *v, seed) for seed in a.seeds for name, v in programs().items() if not a.only or name in a.only]
        for name, f, larger, seed in todo[k::n]:
            line = json.dumps(one(name, f, larger, seed))
            print(line, flush=True)
            with open(a.file, "a") as out:
                out.write(line + "\n")
