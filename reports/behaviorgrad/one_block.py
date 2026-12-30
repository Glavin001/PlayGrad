"""Item 2c of docs/roadmap.md: does the gradient let the same network learn a simulator step from far fewer runs?

    python reports/behaviorgrad/one_block.py check                      the simulators alone, without any student
    python reports/behaviorgrad/one_block.py cost                       how long a step takes with and without its gradient
    python reports/behaviorgrad/one_block.py run  OUT.jsonl [--part 0/4] [--seeds 20 21] [--only springs4] [--runs 32 128] [--who gradient] [--building]
    python reports/behaviorgrad/one_block.py tune OUT.jsonl [--part 0/4]
    python reports/behaviorgrad/one_block.py show OUT.jsonl             the tables and the marks

--building: only 1 and 5 times the length, the ones that may be looked at while building.
Protocol and results: docs/research/one-block.md
"""
import argparse
import functools
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from behaviorgrad import steps
from behaviorgrad.calculation import compiled
from behaviorgrad.programs.simulators import Simulator

SEEDS, RUNS, FEWER = range(100, 110), tuple(2 ** i for i in range(12)), (1, 4, 16, 64, 256, 1024)
MARKED = ("springs", 4), ("tanks", 6)  # both 12 numbers in. The first one is the test, the second one confirms it
BLOCKS = *MARKED, ("springs", 1), ("springs", 2), ("tanks", 2), ("tanks", 12), ("balls", 1)
PRACTISED, TIMES, BUILDING, PROBLEMS = 5, (1, 5, 10), (1, 5), 200
FACTOR, STOP, OF_TEN, PART, WRONG = 10, 3, 9, .5, 2  # the marks. PART: the limit, as a part of the error of the best straight line
WITHOUT, LONGER = steps.SHOW[:3], 2.15     # LONGER: so much longer a training with the gradient takes, measured beforehand
WHO = {  # name: (what the student is shown, the gradient is multiplied by this, rules, updates)
    "gradient": (steps.SHOW, 1, "inside", 3000),
    "no gradient": (WITHOUT, 1, "inside", 3000),
    "wrong gradient": (steps.SHOW, -1, "inside", 3000),
    "no gradient, same time": (WITHOUT, 1, "inside", int(3000 * LONGER)),
    "gradient, default": (steps.SHOW, 1, True, 3000),
    "no gradient, default": (WITHOUT, 1, True, 3000)}
SOME = {"wrong gradient": (16, 128, 1024), "gradient, default": FEWER, "no gradient, default": FEWER}  # these have no mark
TRIED = {True: [(r, w) for r in (.003, .01, .03) for w in (.1, 1.)], False: [(r, 1.) for r in (.001, .003, .006, .01, .02, .03)]}  # with a gradient, without: rate and weight of the gradient
CHOSEN = {("springs", "gradient"): (.003, .1), ("springs", "no gradient"): (.01, 1.), ("springs", "wrong gradient"): (.003, .1),  # (kind, name): (rate, weight), from tune
          ("tanks", "gradient"): (.03, 1.), ("tanks", "no gradient"): (.03, 1.), ("tanks", "wrong gradient"): (.003, .1)}
CHOSEN |= {("balls", who): setting for (kind, who), setting in CHOSEN.items() if kind == "springs"}


@functools.lru_cache(maxsize=None)
def drawn(kind, N, seed):
    """(the simulator, its practice runs, the best straight line)"""
    s = Simulator(kind, N, seed)
    many = s.draw(np.random.default_rng([9, seed]), PRACTISED, 4000)
    z, y, _ = lessons(s, many)
    line = np.linalg.lstsq(np.c_[z, np.ones(len(z))], y, rcond=None)[0]
    return s, s.draw(np.random.default_rng(seed), PRACTISED, max(RUNS)), line


program = functools.lru_cache(maxsize=None)(lambda kind, N, seed, n: drawn(kind, N, seed)[0].program(n))


def pushes(s, x): return x[:, s.states:].reshape(len(x), -1, s.inputs - s.states)


def lessons(s, x):
    """(what goes into the block, what comes out, how many hits there were), one row for every step of every run"""
    states, hits = s.path(x)
    z = np.concatenate([np.concatenate([x[:, None, :s.states], states[:, :-1]], 1), pushes(s, x)], 2)
    return z.reshape(-1, s.inputs), states.reshape(-1, s.states), hits.reshape(-1)


def follow(s, line, x):
    """The path that the best straight line takes"""
    state, out = x[:, :s.states], []
    for push in pushes(s, x).swapaxes(0, 1):
        state = np.c_[state, push, np.ones(len(x))] @ line
        out.append(state)
    return np.stack(out, 1)


def far(said, right):
    """(error over the whole path, at its end): the average distance divided by the standard deviation, for each number of the state, then the average. None: not a number"""
    out = [float((np.abs(a - b).reshape(-1, b.shape[-1]).mean(0) / b.reshape(-1, b.shape[-1]).std(0)).mean()) for a, b in ((said, right), (said[:, -1], right[:, -1]))]
    return [v if np.isfinite(v) else None for v in out]


def problems(s, seed, times): return s.draw(np.random.default_rng([10 ** 6 + seed, times]), times * PRACTISED, PROBLEMS)


@functools.lru_cache(maxsize=None)
def simple_answers(kind, N, seed, times):
    """The same errors for the best straight line, and for a state that never changes"""
    s, _, line = drawn(kind, N, seed)
    x = problems(s, seed, times)
    right = s.path(x)[0]
    return [far(follow(s, line, x), right), far(np.repeat(x[:, None, :s.states], right.shape[1], 1), right)]


def taught(f, x, seed, show, sign, simple, updates, rate, weight):
    values = steps.Steps.values

    def turned(self, *more, **named):
        gives, slopes, *rest = values(self, *more, **named)
        return gives, sign * slopes, *rest
    steps.Steps.values = turned
    try:
        return steps.teach(f, x, seed, show=show, simple=simple, updates=updates, rate=rate, slope_weight=weight, tell=False)
    finally:
        steps.Steps.values = values


def job(kind, N, seed, who, runs, times, setting=None):
    s, practice, _ = drawn(kind, N, seed)
    show, sign, simple, updates = WHO[who]
    rate, weight = setting or CHOSEN.get((kind, who.replace(", default", "").replace(", same time", "")), (.01, 1.))
    x, start = practice[:runs], time.time()
    student = taught(program(kind, N, seed, PRACTISED), x, seed, show, sign, simple, updates, rate, weight)
    seconds, error = time.time() - start, {}
    for t in times:
        n, asked = t * PRACTISED, problems(s, seed, t)
        f = program(kind, N, seed, n)
        said = np.asarray(student.memory(asked, f)[1])[:, np.asarray(student.at(f)[0].few["cell"])][:, -n * s.states:]
        error[t] = far(said.reshape(len(asked), n, s.states), s.path(asked)[0])
    return dict(kind=kind, N=N, seed=seed, who=who, runs=runs, error=error, line={t: simple_answers(kind, N, seed, t)[0] for t in times}, still={t: simple_answers(kind, N, seed, t)[1] for t in times},
                lessons=runs * PRACTISED, hits=int((lessons(s, x)[2] > 0).sum()), rate=rate, weight=weight, left=len(student.left), updates=updates, seconds=round(seconds, 1))


# What comes out

def pick(rows, **like): return [r for r in rows if all(r[k] == v for k, v in like.items())]


def needed(rows, times, part=PART):
    """How many runs one training series needs: from there on the error stays below the limit. Between two numbers of runs that were tried, the error is taken as a straight line, both on a scale of powers. None: the limit is not reached"""
    rows = sorted(rows, key=lambda r: r["runs"])
    over = [np.log((r["error"][str(times)][0] or 1e9) / (part * r["line"][str(times)][0])) for r in rows]
    bad = [i for i, v in enumerate(over) if v > 0]
    if not bad:
        return rows[0]["runs"]
    if bad[-1] == len(rows) - 1:
        return None
    a, b = bad[-1], bad[-1] + 1
    return float(2 ** (np.log2(rows[a]["runs"]) + over[a] / (over[a] - over[b]) * np.log2(rows[b]["runs"] / rows[a]["runs"])))


def factor(few, many, largest):
    """How many times as many runs the second needs. If it never gets there, at least this many. None: neither gets there"""
    return None if few is None and many is None else (many or largest) / (few or largest)


def verdict(factors):
    """The four outcomes. None left open"""
    none = sum(f is None for f in factors)
    sure = [f or 0 for f in factors]
    if none * 2 >= len(factors):
        return "limit not reached: no answer"
    if sum(f >= FACTOR for f in sure) >= OF_TEN / 10 * len(factors):
        return f"mark met: at least {FACTOR} times"
    return f"below {STOP}: stop calling the gradient the main advantage" if np.median(sure) < STOP else f"between {STOP} and {FACTOR}: helps, mark not met"


def show(rows):
    asked = [t for t in TIMES if str(t) in rows[0]["error"]]
    say = lambda v: "none" if v is None or not np.isfinite(v) else f"{v:.3f}" if v < 10 else f"{v:.0f}"
    middle = lambda v: float(np.median([np.inf if x is None else x for x in v]))
    for kind, N in [b for b in BLOCKS if pick(rows, kind=b[0], N=b[1])]:
        here = pick(rows, kind=kind, N=N)
        tried, seeds = sorted({r["runs"] for r in here}), sorted({r["seed"] for r in here})
        one = [pick(here, seed=s)[0] for s in seeds]
        d = Simulator(kind, N, 0).inputs
        print(f"\n**{kind}, N = {N}: {d} numbers in.** Trainings: {len(seeds)}. Steps with a collision among the lessons: {sum(r['hits'] for r in here) / sum(r['lessons'] for r in here):.0%}. " + " ".join(
            f"At {t} times the length: best straight line {middle([r['line'][str(t)][0] for r in one]):.3f}, no change {middle([r['still'][str(t)][0] for r in one]):.3f}." for t in asked) + "\n")
        print("| Student | Length | " + " | ".join(f"{r} runs" for r in tried) + " | Runs needed |\n|---|---:|" + "---:|" * (len(tried) + 1))
        need = {}
        for who in WHO:
            if mine := pick(here, who=who):
                for t in asked:
                    if who != "wrong gradient":
                        need[who, t] = [needed(pick(mine, seed=s), t) for s in seeds]
                    print(f"| {who} | {t} | " + " | ".join(say(middle([r["error"][str(t)][0] for r in pick(mine, runs=n)])) if pick(mine, runs=n) else "" for n in tried) + f" | {'' if who == "wrong gradient" else say(m).split('.')[0] if (m := middle(need[who, t])) < np.inf else 'never'} |")
        if wrong := pick(here, who="wrong gradient", runs=128):
            for t in asked:
                pairs = [(r["error"][str(t)][0], pick(here, who="no gradient", runs=128, seed=r["seed"])[0]["error"][str(t)][0]) for r in wrong]
                print(f"\nWrong gradient, 128 runs, {t} times: at least {WRONG} times the error without gradient in {sum(a is None or b is not None and a >= WRONG * b for a, b in pairs)} of {len(pairs)}")
        for many, few in ("no gradient", "gradient"), ("no gradient, same time", "gradient"), ("no gradient, default", "gradient, default"):
            for t in asked:
                if (many, t) in need and (few, t) in need:
                    f = [factor(a, b, max(tried)) for a, b in zip(need[few, t], need[many, t])]
                    sure = [v for v in f if v is not None]
                    stricter = [v for s in seeds if (v := factor(*(needed(pick(here, who=w, seed=s), t, PART / 2) for w in (few, many)), max(tried))) is not None]
                    print(f"\n{many} / {few}, {t} times: " + (f"factor {np.median(sure):.1f} (lowest {min(sure):.1f}, highest {max(sure):.1f}), counting allows {1 + d}. " if sure else "") + verdict(f) + (f". With half the limit: {np.median(stricter):.1f} in {len(stricter)} of {len(seeds)}" if stricter else ". With half the limit: neither gets there"))


def choose(rows):
    """The setting with the lowest error, on a scale of powers, for each student"""
    out = {}
    for kind, who in sorted({(r["kind"], r["who"]) for r in rows}):
        mine = pick(rows, kind=kind, who=who)
        score = {s: np.mean([np.log(min(r["error"][t][0] or 10, 10)) for r in mine if (r["rate"], r["weight"]) == s for t in ("1", "5")]) for s in sorted({(r["rate"], r["weight"]) for r in mine})}
        out[kind, who] = min(score, key=score.get)
        print(kind, who, {s: round(float(np.exp(v)), 3) for s, v in score.items()}, "->", out[kind, who])
    return out


# The simulators alone

def check(seeds, runs=300):
    print("| Block | Numbers in | Steps with a collision | Difference of 0.001 at the start, after 50 steps: median | Runs still apart by more than 0.01 | States outside of the practised range, 50 steps | Best straight line: 5, 25, 50 steps | No change, 50 steps |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for kind, N in BLOCKS:
        out = []
        for seed in seeds:
            s, practice, _ = drawn(kind, N, seed)
            x = problems(s, seed, 10)
            z, _, hits = lessons(s, x)
            moved = x.copy()
            moved[:, :s.states] += 1e-3 * np.random.default_rng(seed).choice([-1, 1], (len(x), s.states))
            apart = np.abs(s.path(moved)[0][:, -1] - s.path(x)[0][:, -1]).max(1)
            seen = lessons(s, practice)[0]
            out.append([(hits > 0).mean(), np.median(apart), (apart > .01).mean(), ((z < seen.min(0)) | (z > seen.max(0))).any(1).mean(), *(simple_answers(kind, N, seed, t)[0][0] for t in TIMES), simple_answers(kind, N, seed, 10)[1][0]])
        a, b, c, d, *line, still = np.mean(out, 0)
        print(f"| {kind}, N = {N} | {s.inputs} | {a:.0%} | {b:.0e} | {c:.1%} | {d:.2%} | {', '.join(f'{v:.2f}' for v in line)} | {still:.2f} |", flush=True)


def cost(rows=4096):
    print("| Block | Numbers in, out | Slopes forwards | Slopes backwards | By trying out each number |\n|---|---:|---:|---:|---:|")
    for kind, N in BLOCKS:
        s = Simulator(kind, N, 20)
        z, seconds = jnp.asarray(np.random.default_rng(0).uniform(-1, 1, (rows, s.inputs)), jnp.float32), []
        for f in s.block, lambda z: (s.block(z), jax.jacfwd(s.block)(z)), lambda z: (s.block(z), jax.jacrev(s.block)(z)):
            g = jax.jit(jax.vmap(f))
            jax.block_until_ready(g(z))
            took = []
            for _ in range(30):
                start = time.perf_counter()
                jax.block_until_ready(g(z))
                took.append(time.perf_counter() - start)
            seconds.append(np.median(took))
        print(f"| {kind}, N = {N} | {s.inputs}, {s.states} | {seconds[1] / seconds[0]:.1f} | {seconds[2] / seconds[0]:.1f} | {1 + s.inputs} |", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["check", "cost", "run", "tune", "show"])
    p.add_argument("files", nargs="*")
    p.add_argument("--part", default="0/1")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--only", nargs="+", choices=[f"{k}{n}" for k, n in BLOCKS])
    p.add_argument("--runs", type=int, nargs="+")
    p.add_argument("--who", nargs="+", choices=list(WHO))
    p.add_argument("--building", action="store_true")
    a = p.parse_args()
    read = lambda name: [json.loads(line) for line in open(name)] if os.path.exists(name) else []
    k, n = map(int, a.part.split("/"))
    if a.what == "check":
        check(a.seeds or [20, 21, 22, 23])
    elif a.what == "cost":
        cost()
    elif a.what == "show":
        show([r for name in a.files for r in read(name)])
    else:
        tune, blocks = a.what == "tune", [b for b in BLOCKS if not a.only or f"{b[0]}{b[1]}" in a.only]
        if tune:
            work = [(kind, N, seed, who, runs, setting) for kind, N in MARKED if (kind, N) in blocks for seed in a.seeds or (20, 21) for who in ("gradient", "no gradient", "wrong gradient") for runs in a.runs or (32, 128) for setting in TRIED[who != "no gradient"]]
        else:
            work = [(kind, N, seed, who, runs, None) for kind, N in blocks for seed in a.seeds or (SEEDS if (kind, N) in MARKED else SEEDS[:5]) for who in a.who or WHO
                    for runs in a.runs or (SOME.get(who, RUNS) if (kind, N) in MARKED else FEWER) if (kind, N) in MARKED or who in ("gradient", "no gradient")]
        done = {(r["kind"], r["N"], r["seed"], r["who"], r["runs"], (r["rate"], r["weight"]) if tune else None) for r in read(a.files[0])}
        last = None
        for kind, N, seed, who, runs, setting in work[k::n]:
            if (kind, N, seed, who, runs, setting) in done:
                continue
            if last not in (None, (kind, N, seed)):  # keep memory low
                for cache in drawn, program, simple_answers, steps.steps_of, compiled:
                    cache.cache_clear()
                jax.clear_caches()
            last = kind, N, seed
            row = job(kind, N, seed, who, runs, BUILDING if tune or a.building else TIMES, setting)
            with open(a.files[0], "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
