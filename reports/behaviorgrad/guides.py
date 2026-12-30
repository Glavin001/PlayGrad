"""How firmly should a student be held to the known method? Protocol and results: docs/research/behaviorgrad.md, Part 3. Run from the repository root:

    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/guides.py WORLD GUIDE SEED
    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/guides.py --study OUT.jsonl
    python reports/behaviorgrad/guides.py --table OUT.jsonl
"""
from concurrent.futures import ThreadPoolExecutor
import json
import random
import statistics
import subprocess
import sys
import time

GUIDES = "method", "relax", "true"
WORLDS = {"sort five": 300_000, "sort six": 1_000_000, "gate": 60_000_000}  # moves that may be simulated, judging included


def run(world, guide, seed):
    import behaviorgrad as bg
    from behaviorgrad.programs import gate, sorting
    program, began = {"sort five": sorting.Sort5, "sort six": sorting.Sort6, "gate": gate.Clumsy}[world], time.time()
    t = bg.task(program)
    # without a hint most games are lost and teach nothing, so it may play more of them between two updates
    r = bg.teach(t, guide=guide, teacher=None if guide == "true" else bg.Coach(t), seed=seed, budget=WORLDS[world], games=1024 if world == "gate" and guide == "true" else 64)
    rng, won = random.Random(12345), []
    starts = [t.start(rng) for _ in range(200 if world == "gate" else 1)]
    for s in starts:
        states, moves = bg.play(t, r.choose, start=s)
        if states[-1].stage == bg.WIN:
            won.append(len(moves))
    return dict(world=world, guide=guide, seed=seed, won=100 * len(won) / len(starts), steps=statistics.mean(won) if won else None,
                algorithm=" ".join(m.args[0][1] for m in moves) if won and world != "gate" else None, moves=r.cost["moves simulated"], seconds=round(time.time() - began))


def one(job): return subprocess.run([sys.executable, __file__, *map(str, job)], stdout=subprocess.PIPE, text=True, check=True).stdout


def study(path):
    with open(path, "a") as out, ThreadPoolExecutor(2) as pool:
        for line in pool.map(one, [(w, g, s) for s in range(10, 20) for w in WORLDS for g in GUIDES]):
            out.write(line)
            out.flush()


def gap(a, b, key):
    """Mean paired difference with its 95% interval, over seeds where both have a value"""
    d = [a[s][key] - b[s][key] for s in a if s in b and a[s][key] is not None and b[s][key] is not None]
    if len(d) < 10:
        return f"only {len(d)} of 10 pairs"
    half = 2.262 * statistics.stdev(d) / len(d) ** .5
    return f"{statistics.mean(d):+.1f} ({statistics.mean(d) - half:+.1f} to {statistics.mean(d) + half:+.1f})"


def table(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows.setdefault((r["world"], r["guide"]), {})[r["seed"]] = r
    print("| World | Guide | Runs | Games won | Steps of the wins | Different algorithms | Moves simulated |\n|---|---|---:|---:|---:|---:|---:|")
    for (w, g), by in sorted(rows.items(), key=lambda kv: (list(WORLDS).index(kv[0][0]), GUIDES.index(kv[0][1]))):
        steps, ways = [r["steps"] for r in by.values() if r["steps"]], {r["algorithm"] for r in by.values() if r["algorithm"]}
        print(f"| {w} | {g} | {len(by)} | {statistics.mean(r['won'] for r in by.values()):.0f}% | {f'{statistics.mean(steps):.1f} ({min(steps):.1f} to {max(steps):.1f})' if steps else 'none'} | {len(ways) or ''} | {statistics.mean(r['moves'] for r in by.values()):,.0f} |")
    print("\n| Comparison | " + " | ".join(WORLDS) + " |\n|---|" + "---|" * len(WORLDS))
    for name, a, b, key in (("steps, relax against method", "relax", "method", "steps"), ("steps, relax against true", "relax", "true", "steps"), ("games won, relax against true", "relax", "true", "won")):
        print(f"| {name} | " + " | ".join(gap(rows[w, a], rows[w, b], key) for w in WORLDS) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "--study":
        study(sys.argv[2])
    elif sys.argv[1] == "--table":
        table(sys.argv[2])
    else:
        print(json.dumps(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))))
