"""Can a student handle a move of a sort it never met? Protocol and results: docs/research/new-moves.md

    PYTHONPATH=. python reports/behaviorgrad/kinds.py --make KIND FOLDER                  # one of KINDS, or base
    PYTHONPATH=. python reports/behaviorgrad/kinds.py --more KIND FOLDER PART             # for the second round: one of 4 parts
    PYTHONPATH=. python reports/behaviorgrad/kinds.py --amounts DATA OUT.jsonl now|turns  # its students
    PYTHONPATH=. python reports/behaviorgrad/kinds.py --limits DATA OUT.jsonl ARM         # the third round: one of LIMITS
    PYTHONPATH=. python reports/behaviorgrad/kinds.py DATA OUT.jsonl [now|turns]          # all students of one description
    python reports/behaviorgrad/kinds.py --table OUT.jsonl
"""
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).parent))
import many

FIELDS, OPTIONS = 4, 6
UPDATES, RATE, SEEDS = 6400, .003, range(10)
ARMS = "no other sorts", "4 other sorts", "16 other sorts", "the same sorts"
AMOUNTS = "512", "2048", "8192"  # programs, in the second round
LIMITS = {"8192, 4x longer": (16 * UPDATES, 48), "8192, twice as wide": (4 * UPDATES, 96)}  # updates and width, in the third round
BASE = "trade", "more", "less", "pour"
KINDS = ("swap", "halve", "double", "sum", "minus", "gap", "larger", "smaller", "mirror", "clear", "fill", "copy", "turn", "rest", "pair", "clock", "split", "merge", "all", "equal")


def move(kind, r, names, room):
    """One option of this sort, on things picked by chance"""
    import behaviorgrad as bg
    a, b, c = r.sample(names, 3)
    x, y = r.randint(1, 2), r.randint(1, 2)
    A, B, C = (lambda s, k=k: getattr(s, k) for k in (a, b, c))

    def pour(s):
        m = bg.min(A(s), room[b] - B(s))
        return {a: A(s) - m, b: B(s) + m}

    def equal(s):
        bg.need(A(s) == B(s))
        return {c: C(s) + 2}
    change = dict(
        trade=lambda s: {a: A(s) - x, b: B(s) + y}, more=lambda s: {a: A(s) + x}, less=lambda s: {a: A(s) - x}, pour=pour,
        swap=lambda s: {a: B(s), b: A(s)}, halve=lambda s: {a: A(s) // 2}, double=lambda s: {a: 2 * A(s)}, sum=lambda s: {a: A(s) + B(s)}, minus=lambda s: {a: A(s) - B(s)},
        gap=lambda s: {a: bg.abs(A(s) - B(s))}, larger=lambda s: {a: bg.max(A(s), B(s))}, smaller=lambda s: {a: bg.min(A(s), B(s))}, mirror=lambda s: {a: room[a] - A(s)},
        clear=lambda s: {a: 0}, fill=lambda s: {a: room[a]}, copy=lambda s: {a: B(s)}, turn=lambda s: {a: B(s), b: C(s), c: A(s)}, rest=lambda s: {a: A(s) % 3},
        pair=lambda s: {a: A(s) + 1 - 2 * (A(s) % 2)}, clock=lambda s: {a: (A(s) + 1) % (room[a] + 1)}, split=lambda s: {a: A(s) - A(s) // 2, b: B(s) + A(s) // 2},
        merge=lambda s: {a: A(s) + B(s), b: 0}, all=lambda s: {k: getattr(s, k) + 1 for k in (a, b, c)}, equal=equal)[kind]

    def act(s):
        for k, v in change(s).items():
            bg.need(v >= 0)
            bg.need(v <= room[k])
            setattr(s, k, v)
    return act


def source(kind):
    """Two to four base moves and one of this sort, which is needed: without it the goal is further away or out of reach"""
    import behaviorgrad as bg

    def make(r):
        names = [f"q{i}" for i in range(r.randint(3, 4))]
        room = {k: r.randint(3, 7) for k in names}
        acts = [move(r.choice(BASE), r, names, room) for _ in range(r.randint(2, 4))]
        special = move(r.choice(BASE) if kind == "base" else kind, r, names, room)
        want, exact = {k: r.randint(1, room[k]) for k in r.sample(names, r.randint(1, 2))}, r.random() < .5
        def goal(s): return sum((bg.abs(getattr(s, k) - v) if exact else bg.max(0, v - getattr(s, k))) for k, v in want.items()) <= 0
        fields = {k: bg.Count(0, room[k], start=r.choice([0, r.randint(0, room[k])])) for k in names}
        return many._program(fields, [*acts, special], goal), [[len(acts)]]
    return make


def make(kind, folder):
    many.FIELDS, many.OPTIONS = FIELDS, OPTIONS
    train, test = Path(folder) / "train" / f"{kind}.npz", Path(folder) / "test" / f"{kind}.npz"
    for p in (train, test):
        p.parent.mkdir(parents=True, exist_ok=True)
    many.make(kind, test, 100 if kind == "base" else 40, 1, None, source(kind), turns=True)
    many.make(kind, train, 512 if kind == "base" else 64, 2, test, source(kind), turns=True)


def more(kind, folder, part):
    """A quarter of the training programs of the second round. Parts may share some, gather() keeps one of each."""
    many.FIELDS, many.OPTIONS = FIELDS, OPTIONS
    path = Path(folder) / "more" / f"{kind}.{part}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    many.make(kind, path, 1100 if kind == "base" else 70, 10 + part, Path(folder) / "test" / f"{kind}.npz", source(kind), turns=True)


def join_parts(folder):
    """The parts as one train folder, every program once: 4,096 with base moves and 256 of each sort"""
    import numpy as np
    for kind in ("base", *KINDS):
        out, seen, firsts, names, at = {}, set(), [], [], 0
        for part in range(4):
            d = dict(np.load(Path(folder) / "more" / f"{kind}.{part}.npz"))
            for name, a, b in zip(d["names"], d["first"], [*d["first"][1:], len(d["won"])]):
                if name in seen or len(names) == (4096 if kind == "base" else 256):
                    continue
                seen.add(name)
                names.append(name)
                firsts.append(at)
                for k, v in d.items():
                    if k not in ("first", "names"):
                        out.setdefault(k, []).append(v[a:b] - a + at if k == "next" else v[a:b])
                at += b - a
        assert len(names) == (4096 if kind == "base" else 256), (kind, len(names))
        np.savez_compressed(Path(folder) / "train" / f"{kind}.npz", first=np.array(firsts), names=np.array(names), **{k: np.concatenate(v) for k, v in out.items()})


def sorts(seed):
    """Four sorts nobody trains on but the last arm, and the other sixteen in a random order. Five seeds go once through all twenty."""
    order = random.Random(f"folds {seed // 5}").sample(KINDS, 20)
    new = order[seed % 5 * 4:][:4]
    return new, random.Random(f"others {seed}").sample([k for k in KINDS if k not in new], 16)


def parts(arm, seed):
    """512 programs in every arm of the first round: at least half of them only have base moves"""
    new, others = sorts(seed)
    if arm in AMOUNTS or arm in LIMITS:
        amount = int(arm.split(",")[0])
        return [("base", amount // 2)] + [(k, amount // 32) for k in others]
    return {"no other sorts": [("base", 512)], "4 other sorts": [("base", 256)] + [(k, 64) for k in others[:4]], "16 other sorts": [("base", 256)] + [(k, 16) for k in others],
            "the same sorts": [("base", 256)] + [(k, 64) for k in new]}[arm]


def study(folder, out, reads, arms=ARMS, seeds=SEEDS, updates=UPDATES):
    import numpy as np
    import fast
    names = ("base", *KINDS)
    table, where = fast.gather(folder, names)
    if reads == "now":
        table.pop("turns", None)
    d, place, began = many.put(table), {f: i for i, f in enumerate(table["first"])}, time.time()
    jobs = [(a, s, np.concatenate([where["train"][n][:k] for n, k in parts(a, s)])) for a in arms for s in seeds]
    won = fast.teach(table, d, [(s, p) for _, s, p in jobs], "judge", updates, RATE)
    with open(out, "a") as f:
        for (arm, s, own), w in zip(jobs, won):
            def score(firsts): return round(100 * float(w[[place[i] for i in firsts]].mean()), 1)
            each = {n: score(where["test"][n]) for n in names}
            f.write(json.dumps(dict(arm=arm, reads=reads, seed=s, trained=score(own), base=each["base"], new=round(statistics.mean(each[k] for k in sorts(s)[0]), 1),
                                    each=each, seconds=round(time.time() - began, 1))) + "\n")


def table(path):
    by = {}
    for line in open(path):
        r = json.loads(line)
        by.setdefault((r["reads"], r["arm"]), {})[r["seed"]] = r
    print("| It reads | Besides base moves it trained on | Its own programs | New programs, base moves | A new sort of move |\n|---|---|---:|---:|---:|")
    for reads in ("now", "turns"):
        for arm in ARMS:
            if (reads, arm) in by:
                print(f"| {reads} | {arm} | " + " | ".join(f"{statistics.mean(r[k] for r in by[reads, arm].values()):.1f}" for k in ("trained", "base", "new")) + " |")

    def show(name, f):
        d = [f(s) for s in SEEDS]
        half = 2.262 * statistics.stdev(d) / math.sqrt(len(d))  # ten seeds
        print(f"| {name} | {statistics.mean(d):+.1f} ({statistics.mean(d) - half:+.1f} to {statistics.mean(d) + half:+.1f}) |")
    def new(reads, arm): return lambda s: by[reads, arm][s]["new"]
    print("\n| New sort of move | Points (95% interval) |\n|---|---|")
    none, few, lots, same = ARMS
    for reads in ("now", "turns"):
        show(f"{reads}: 16 other sorts against none", lambda s: new(reads, lots)(s) - new(reads, none)(s))
        show(f"{reads}: 16 other sorts against 4", lambda s: new(reads, lots)(s) - new(reads, few)(s))
        show(f"{reads}: still missing against the same sorts", lambda s: new(reads, same)(s) - new(reads, lots)(s))
    show("turns against now, 16 other sorts", lambda s: new("turns", lots)(s) - new("now", lots)(s))
    show("turns against now, no other sorts", lambda s: new("turns", none)(s) - new("now", none)(s))
    print("\n| Sort, when new | " + " | ".join(f"{reads}, 16 others" for reads in ("now", "turns")) + " |\n|---|---:|---:|")
    for k in KINDS:
        print(f"| {k} | " + " | ".join(f"{statistics.mean(r['each'][k] for s, r in by[reads, lots].items() if k in sorts(s)[0]):.0f}" for reads in ("now", "turns")) + " |")


def amounts(path):
    """The table of the second round"""
    by = {(r["arm"], r["seed"]): r for r in map(json.loads, open(path))}
    print("| Programs | Its own programs | New programs, base moves | A new sort of move |\n|---:|---:|---:|---:|")
    for arm in AMOUNTS:
        print(f"| {int(arm):,} | " + " | ".join(f"{statistics.mean(by[arm, s][k] for s in SEEDS):.1f}" for k in ("trained", "base", "new")) + " |")
    print("\n| More programs | New programs, base moves | A new sort of move |\n|---|---|---|")
    for few, lots in (("512", "2048"), ("2048", "8192"), ("512", "8192")):
        cells = []
        for k in ("base", "new"):
            d = [by[lots, s][k] - by[few, s][k] for s in SEEDS]
            half = 2.262 * statistics.stdev(d) / math.sqrt(len(d))
            cells.append(f"{statistics.mean(d):+.1f} ({statistics.mean(d) - half:+.1f} to {statistics.mean(d) + half:+.1f})")
        print(f"| {int(lots):,} against {int(few):,} | " + " | ".join(cells) + " |")
    if any((arm, 0) in by for arm in LIMITS):
        print("\n| Against 25,600 updates and width 48 | Its own programs | New programs, base moves | A new sort of move |\n|---|---|---|---|")
    for arm in LIMITS:
        if (arm, 0) in by:
            cells = []
            for k in ("trained", "base", "new"):
                d = [by[arm, s][k] - by["8192", s][k] for s in SEEDS]
                half = 2.262 * statistics.stdev(d) / math.sqrt(len(d))
                cells.append(f"{statistics.mean(by[arm, s][k] for s in SEEDS):.1f}: {statistics.mean(d):+.1f} ({statistics.mean(d) - half:+.1f} to {statistics.mean(d) + half:+.1f})")
            print(f"| {arm.split(', ')[1]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "--make":
        make(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--more":
        more(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif sys.argv[1] == "--join":
        join_parts(sys.argv[2])
    elif sys.argv[1] == "--amounts":
        study(*sys.argv[2:5], arms=AMOUNTS, updates=4 * UPDATES)
    elif sys.argv[1] == "--limits":
        updates, many.WIDTH = LIMITS[sys.argv[4]]
        study(sys.argv[2], sys.argv[3], "now", arms=[sys.argv[4]], updates=updates)
    elif sys.argv[1] == "--table":
        (amounts if json.loads(open(sys.argv[2]).readline())["arm"] in AMOUNTS else table)(sys.argv[2])
    else:
        study(sys.argv[1], sys.argv[2], sys.argv[3])
