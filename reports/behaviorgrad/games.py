"""Roadmap, milestone 1, item 4: does every game in behaviorgrad/programs/ win at least 95%? 10 trainings each, default settings of bg.teach.
The protocol is in docs/research/games.md. Run from the repository root:

    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/games.py Doors 1000        # one training, printed as JSON
    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/games.py --study OUT.jsonl  # all of them, one per core. Goes on where it stopped
    python reports/behaviorgrad/games.py --table OUT.jsonl
"""
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import os
from pathlib import Path
import queue
import random
import statistics
import subprocess
import sys
import threading
import time

SEEDS = range(1000, 1010)
PASS, ENOUGH = .95, 9     # games won in a training, and trainings out of 10. From the roadmap
TEST, MOVES = 1000, 100   # new games after the training, and moves in a game that sets no limit itself
SECONDS = 1800            # a training that takes longer is stopped and counts as not passed
GAMES = {                 # name: (module, class, settings that are not the default)
    "MakeTool": ("workshop", "MakeTool", {}), "Deliver": ("delivery", "Deliver", {}), "Doors": ("doors", "Doors", {}), "Repair": ("repair", "Repair", {}),
    "Cross": ("jump", "Cross", {}), "Adder": ("addition", "Adder", {}), "JustGo": ("run_up", "JustGo", {}), "RunUp": ("run_up", "RunUp", {}),
    "Sort4": ("sorting", "Sort4", {}), "Sort5": ("sorting", "Sort5", {}), "Sort6": ("sorting", "Sort6", {}), "Book": ("recipes", "Book", {}),
    "Through": ("gate", "Through", {}), "Clumsy": ("gate", "Clumsy", {}),
    "Clumsy, budget 60 million": ("gate", "Clumsy", {"budget": 60_000_000})}  # extra, does not count for the item
ONE = "MakeTool", "JustGo", "RunUp", "Sort4", "Sort5", "Sort6"  # one start and no chance, so there is only one game to play


def run(name, seed):
    import behaviorgrad as bg
    module, cls, settings = GAMES[name]
    program = getattr(importlib.import_module(f"behaviorgrad.programs.{module}"), cls)
    began = time.time()
    taught = bg.teach(program, seed=seed, **settings)
    seconds = time.time() - began
    t, rng, long = bg.task(program), random.Random(f"test {seed}"), []
    games = 1 if name in ONE else TEST
    for _ in range(games):
        states, moves = bg.play(program, taught.choose, rng=rng, limit=t.limit or MOVES)
        if states[-1].stage == bg.WIN:
            long.append(len(moves))
    return dict(game=name, seed=seed, won=len(long) / games, games=games, moves_to_win=statistics.mean(long) if long else None, said=taught.wins,
                teacher=taught.teacher, cost=taught.cost, seconds=round(seconds, 1), test_seconds=round(time.time() - began - seconds, 1))


def study(out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["game"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    cores, lock = queue.Queue(), threading.Lock()
    for c in sorted(os.sched_getaffinity(0)):
        cores.put(c)

    def one(job):
        core, began = cores.get(), time.time()
        try:
            p = subprocess.run(["taskset", "-c", str(core), sys.executable, __file__, job[0], str(job[1])], capture_output=True, text=True, timeout=SECONDS)
            row = json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else dict(game=job[0], seed=job[1], error=p.stderr[-600:])
        except subprocess.TimeoutExpired:
            row = dict(game=job[0], seed=job[1], error=f"stopped after {SECONDS} seconds")
        finally:
            cores.put(core)
        with lock, out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(row["game"], row["seed"], row.get("won", row.get("error")), f"{time.time() - began:.0f} s", flush=True)
    jobs = [(g, s) for g in GAMES for s in SEEDS if (g, s) not in done]
    with ThreadPoolExecutor(cores.qsize()) as pool:
        list(pool.map(one, jobs))


def table(out):
    rows = [json.loads(line) for line in Path(out).read_text().splitlines()]
    def spread(xs, f): return f(xs[0]) if min(xs) == max(xs) else f"{f(statistics.median(xs))} ({f(min(xs))} to {f(max(xs))})"
    print("| Game | Trainings that won at least 95% | Games won, lowest and mean | Moves to win | Simulated moves, median and range | Seconds | Taught by |\n|---|---:|---:|---:|---:|---:|---|")
    for g in GAMES:
        mine = [r for r in rows if r["game"] == g]
        ok = [r for r in mine if "won" in r]
        passed = sum(r["won"] >= PASS for r in ok)
        won = [r["won"] for r in ok]
        need = [r["moves_to_win"] for r in ok if r["moves_to_win"]]
        print(f"| {g} | {passed} of {len(mine)}{'' if passed >= ENOUGH else ', **fails**'} | " + (f"{min(won):.1%}, {statistics.mean(won):.1%} | {statistics.mean(need):.1f}" if need else "0%, 0% | ") + " | "
              + (spread([r["cost"]["moves simulated"] for r in ok], lambda x: f"{x:,.0f}") + " | " + spread([r["seconds"] for r in ok], lambda x: f"{x:.0f}") if ok else " | ") + f" | {', '.join(sorted({r['teacher'] for r in ok}))} |")
    print("\n| Game | Seed | Games won | bg.teach said | Simulated moves | Seconds |\n|---|---:|---:|---:|---:|---:|")
    for r in sorted(rows, key=lambda r: (list(GAMES).index(r["game"]), r["seed"])):
        print(f"| {r['game']} | {r['seed']} | " + (f"{r['won']:.1%} | {r['said']:.0%} | {r['cost']['moves simulated']:,} | {r['seconds']} |" if "won" in r else f"none: {r['error']} | | | |"))


if __name__ == "__main__":
    if sys.argv[1] == "--study":
        study(sys.argv[2])
    elif sys.argv[1] == "--table":
        table(sys.argv[2])
    else:
        print(json.dumps(run(sys.argv[1], int(sys.argv[2]))))
