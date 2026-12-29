"""Known moves in a new mixture, or a new move in a known setting: which one is hard? Protocol and results: docs/research/composition.md

    PYTHONPATH=. python reports/behaviorgrad/together.py --make NAME OUT.npz AMOUNT SEED [OTHER.npz]     # NAME: resources+jugs, resources*, ...
    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/together.py DATA ARM SEED [RATE]
    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/together.py --study DATA OUT.jsonl
    python reports/behaviorgrad/together.py --table OUT.jsonl
    PYTHONPATH=. python reports/behaviorgrad/together.py --untaught DATA
"""
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).parent))
import many
from many import FAMILIES, _program, load

PAIRS = ["+".join(p) for p in itertools.combinations(FAMILIES, 2)]
ALTERED = [f + "*" for f in FAMILIES]
ARMS = "apart", "some mixed", "all mixed", "new move"
UPDATES, RATE = 1600, .003


def mixture(pair):
    """Moves of two families on the same things. Without either of them the goal is further away or out of reach."""
    import behaviorgrad as bg
    kinds = pair.split("+")

    def move(change, room, lamp=None, needs=None):
        """change(state) -> {name: new amount}"""
        def act(s):
            if lamp: bg.need(getattr(s, lamp) >= 1)
            if needs: bg.need(getattr(s, needs[0]) >= needs[1])
            for k, v in change(s).items():
                bg.need(v >= 0)
                bg.need(v <= room[k])
                setattr(s, k, v)
        return act

    def source(r):
        lamps = [f"l{i}" for i in range(r.randint(2, 3))] if "switches" in kinds else []
        names = [f"q{i}" for i in range(r.randint(2, 3))]
        room = {k: r.randint(3, 8) for k in names} | {k: 1 for k in lamps}
        acts = []

        def trade():
            a, b = r.sample(names, 2)
            x, y = r.randint(1, 2), r.randint(1, 3)
            return lambda s: {a: getattr(s, a) - x, b: getattr(s, b) + y}

        def jug():
            a, b = r.sample(names, 2)
            def fill(s): bg.need(getattr(s, a) < room[a]); return {a: room[a]}
            def empty(s): bg.need(getattr(s, a) > 0); return {a: 0}

            def pour(s):
                moved = bg.min(getattr(s, a), room[b] - getattr(s, b))
                bg.need(moved > 0)
                return {a: getattr(s, a) - moved, b: getattr(s, b) + moved}
            return r.choice([fill, empty, pour, pour])

        def register():
            a, b = r.sample(names, 2)
            return r.choice([lambda s: {a: getattr(s, a) + getattr(s, b)}, lambda s: {a: 2 * getattr(s, a)}, lambda s: {a: getattr(s, a) - getattr(s, b)},
                             lambda s: {a: getattr(s, a) + 1}, lambda s: {a: getattr(s, a) - 1}])

        def button():
            hit = r.sample(lamps, r.randint(1, len(lamps)))
            return lambda s: {k: 1 - getattr(s, k) for k in hit}
        for kind in kinds:
            for _ in range(r.randint(2, 4)):
                change = dict(resources=trade, jugs=jug, registers=register, switches=button)[kind]()
                lamp = r.choice(lamps) if lamps and r.random() < .6 else None
                needs = (r.choice(names), r.randint(1, 2)) if kind == "switches" and r.random() < .5 else None
                acts.append((kind, move(change, room, lamp, needs)))
        last = r.choice(kinds)
        if last == "switches":
            def goal(s): return sum(getattr(s, k) for k in lamps) >= len(lamps)
        elif last == "resources":
            want = {k: r.randint(1, room[k]) for k in r.sample(names, r.randint(1, 2))}
            def goal(s): return sum(bg.max(0, v - getattr(s, k)) for k, v in want.items()) <= 0
        else:
            want = {k: r.randint(0, room[k]) for k in r.sample(names, 1 if last == "jugs" else r.randint(1, 2))}
            def goal(s): return sum(bg.abs(getattr(s, k) - v) for k, v in want.items()) <= 0
        fields = {k: bg.Count(0, room[k], start=r.choice([0, r.randint(0, room[k])])) for k in names} | {k: bg.Flag(start=bool(r.getrandbits(1))) for k in lamps}
        return _program(fields, [a for _, a in acts], goal), [[i for i, (k, _) in enumerate(acts) if k == kind] for kind in kinds]
    return source


def altered(family):
    """A program of a known family with one more move of a sort that no family has: swap two amounts, or halve one. The move is needed."""
    import behaviorgrad as bg

    def source(r):
        base = getattr(many, family)(r)
        t = bg.task(base)
        names = list(t.fields)
        a, b = r.sample(names, 2)

        def swap(s):
            x, y = getattr(s, a), getattr(s, b)
            bg.need(y <= t.fields[a].high)
            bg.need(x <= t.fields[b].high)
            setattr(s, a, y)
            setattr(s, b, x)

        def halve(s):
            bg.need(getattr(s, a) >= 2)
            setattr(s, a, getattr(s, a) // 2)
        new = swap if family == "switches" or r.random() < .5 else halve
        return type("Made", (base,), dict(extra=bg.action(new))), [[len(t.moves)]]
    return source


def make(name, path, amount, seed, other=None):
    many.make(name, path, amount, seed, other, altered(name[:-1]) if name.endswith("*") else mixture(name))


def practice(seed):
    """Three of the six pairs, with every family in them. The next seed gets the other three."""
    a, b, c, d = random.Random(seed // 2).sample(FAMILIES, 4)
    mine = {"+".join(sorted(p, key=FAMILIES.index)) for p in ((a, b), (b, c), (c, d))}
    return [p for p in PAIRS if (p in mine) == (seed % 2 == 0)]


def parts(arm, seed):
    """What each student trains on, as (name, amount). 512 programs in every arm, or as near as it divides"""
    if arm == "apart":
        return [(f, 128) for f in FAMILIES]
    rest = {"some mixed": [(p, 85) for p in practice(seed)], "all mixed": [(p, 43) for p in PAIRS], "new move": [(f, 64) for f in ALTERED]}[arm]
    return [(f, 64) for f in FAMILIES] + rest


def run(folder, arm, seed, rate=None):
    import numpy as np
    began, folder, names = time.time(), Path(folder), parts(arm, seed)
    train = many.join([load(folder / "train", n) for n, _ in names], [k for _, k in names])
    params, moves = many.fit(train, "judge", UPDATES, rate or RATE, seed)
    wins = many.tools(many.network()[1])[2]
    def score(n, side="test"): return round(100 * float(many.share(wins, params, many.put(load(folder / side, n))).mean()), 1)
    each = {n: score(n) for n in (*FAMILIES, *PAIRS, *ALTERED)}
    unseen = [p for p in PAIRS if p not in practice(seed)]
    return dict(arm=arm, seed=seed, rate=rate or RATE, trained=round(100 * float(many.share(wins, params, many.put(train)).mean()), 1),
                known=round(float(np.mean([each[f] for f in FAMILIES])), 1), mixed=round(float(np.mean([each[p] for p in unseen])), 1),
                new=round(float(np.mean([each[f] for f in ALTERED])), 1), each=each, moves=moves, seconds=round(time.time() - began))


def table(path):
    arms = {}
    for line in open(path):
        r = json.loads(line)
        arms.setdefault(r["arm"], {})[r["seed"]] = r
    print("| Trained on | Runs | Its own programs | Known families | Known moves, new mixture | New move |\n|---|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        if arm in arms:
            print(f"| {arm} | {len(arms[arm])} | " + " | ".join(f"{statistics.mean(r[k] for r in arms[arm].values()):.1f}" for k in ("trained", "known", "mixed", "new")) + " |")

    def show(name, d):
        half = 2.365 * statistics.stdev(d) / math.sqrt(len(d))  # eight seeds
        print(f"| {name} | {statistics.mean(d):+.1f} ({statistics.mean(d) - half:+.1f} to {statistics.mean(d) + half:+.1f}) |")
    apart, some, both, move = (arms[a] for a in ARMS)
    seeds = sorted(set(apart) & set(some) & set(both) & set(move))
    print("\n| Question | Points (95% interval) |\n|---|---|")
    show("Missing on new mixtures: all mixed against apart", [both[s]["mixed"] - apart[s]["mixed"] for s in seeds])
    show("Missing on new moves: new move against apart", [move[s]["new"] - apart[s]["new"] for s in seeds])
    show("Kept without practice, mixtures minus moves, in % of what practice reaches", [100 * (apart[s]["mixed"] / both[s]["mixed"] - apart[s]["new"] / move[s]["new"]) for s in seeds])
    show("Mixing other pairs helps: some mixed against apart", [some[s]["mixed"] - apart[s]["mixed"] for s in seeds])
    print("\n| Programs | " + " | ".join(ARMS) + " |\n|---|" + "---:|" * len(ARMS))
    for n in (*FAMILIES, *PAIRS, *ALTERED):
        print(f"| {n} | " + " | ".join(f"{statistics.mean(r['each'][n] for r in arms[a].values()):.0f}" for a in ARMS) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "--make":
        make(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), *sys.argv[6:7])
    elif sys.argv[1] == "--study":
        many.study(sys.argv[2], sys.argv[3], sys.argv[4:] or ARMS, script=__file__)
    elif sys.argv[1] == "--untaught":
        many.untaught(sys.argv[2], (*FAMILIES, *PAIRS, *ALTERED))
    elif sys.argv[1] == "--table":
        table(sys.argv[2])
    else:
        print(json.dumps(run(sys.argv[1], sys.argv[2], int(sys.argv[3]), *map(float, sys.argv[4:5]))))
