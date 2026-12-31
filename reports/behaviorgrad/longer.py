"""Item 2b of docs/roadmap.md: practised on short inputs, asked about much longer ones.

    python reports/behaviorgrad/longer.py run  OUT.jsonl [--part 0/4] [--seeds 20] [--only add matrices] [--building]
    python reports/behaviorgrad/longer.py show OUT.jsonl

--building: only 20 digits and 5 times the size, the ones that may be looked at while building.
Protocol and results: docs/research/longer-inputs.md
"""
import argparse
import functools
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from behaviorgrad import steps
from behaviorgrad.calculation import compiled
from behaviorgrad.programs.natural import VERSIONS, addition

SEEDS, RUNS, DIGITS, PROBLEMS = range(100, 110), 50, 5, 200
LONG, TIMES = (5, 10, 20, 30, 40, 50, 100), (1, 5, 10)
RIGHT, ERROR, OF_TEN = .99, .05, 9  # the marks: share of problems with every digit right, error, trainings that have to meet them
WITHOUT = tuple(s for s in steps.SHOW if s != "slopes")
OURS = {  # name: how steps.teach is called
    "with the gradient": dict(show=steps.SHOW), "without the gradient": dict(show=WITHOUT),
    "networks only": dict(show=steps.SHOW, simple=False)}  # what bg.teach did before
READERS = {"digit by digit, 50 runs": 50, "digit by digit, 5,000 runs": 5000}
program = functools.lru_cache(maxsize=None)(lambda make, n: make(n))  # the same program is set up only once


# Addition

def sums(rng, n, problems):
    """Two numbers with n digits, the last digit first. Half of the problems have long chains of carries. The right digits of the sum come from Python's own numbers"""
    a, b = rng.integers(0, 10, (2, problems, n))
    b = np.where((rng.random((problems, 1)) < .5) & (rng.random((problems, n)) < .8), 9 - a, b)
    whole = lambda v: int("".join(map(str, v[::-1])))
    return a, b, np.array([[int(d) for d in str(whole(p) + whole(q)).zfill(n + 1)[::-1]] for p, q in zip(a.tolist(), b.tolist())])


def ours(seed, how, sizes):
    f = program(addition, DIGITS)
    a, b, _ = sums(np.random.default_rng(seed), DIGITS, RUNS)
    t, out = steps.teach(f, np.concatenate([a, b], 1).astype(np.float32), seed, **OURS[how]), {}
    for n in sizes:
        a, b, right = sums(np.random.default_rng(10 ** 6 + seed), n, PROBLEMS)
        g = program(addition, n)
        try:
            d = t.at(g)[0]
            place = {c.index[-1]: i for i, c in enumerate(d.steps.cells) if c.table.startswith("digits")}
            carry, memory = (np.concatenate(v) for v in zip(*(map(np.asarray, t.memory(x, g)) for x in np.split(np.concatenate([a, b], 1).astype(np.float32), 4))))
            said = np.concatenate([memory[:, [place[i] for i in range(n)]], carry[:, None]], 1)
            out[n] = float((np.abs(said - right) < .5).all(1).mean())
        except ValueError as e:  # a place that is not there
            out[n] = 0.
    return out


def reader(seed, runs, sizes, updates=4000, width=64):
    """A recurrent network (GRU). It reads the digits of both numbers from the last to the first and says a digit of the sum after each pair, and one more at the end.
    It is taught with the right sums only, and can be asked about any length."""
    a, b, right = sums(np.random.default_rng(seed), DIGITS, runs)
    see = lambda a, b: jnp.concatenate([jnp.concatenate([jax.nn.one_hot(a, 11), jax.nn.one_hot(b, 11)], -1), jnp.tile(jax.nn.one_hot(jnp.array([10, 21]), 22).sum(0), (len(a), 1, 1))], 1)  # the last input says: that was all
    keys = jax.random.split(jax.random.key(seed), 3)
    params = dict(gate=jax.random.normal(keys[0], (22 + width, 2 * width)) / (22 + width) ** .5, new=jax.random.normal(keys[1], (22 + width, width)) / (22 + width) ** .5,
                  out=jax.random.normal(keys[2], (width, 10)) * .1, gate0=jnp.zeros(2 * width), new0=jnp.zeros(width), out0=jnp.zeros(10))

    def says(p, x):
        def one(h, x):
            z, r = jnp.split(jax.nn.sigmoid(jnp.concatenate([x, h], -1) @ p["gate"] + p["gate0"]), 2, -1)
            h = z * h + (1 - z) * jnp.tanh(jnp.concatenate([x, r * h], -1) @ p["new"] + p["new0"])
            return h, h @ p["out"] + p["out0"]
        return jnp.moveaxis(jax.lax.scan(one, jnp.zeros((len(x), width)), jnp.moveaxis(x, 1, 0))[1], 0, 1)
    x, y, opt = see(a, b), jnp.asarray(right), optax.chain(optax.clip_by_global_norm(1.), optax.adam(optax.cosine_decay_schedule(3e-3, updates)))

    @jax.jit
    def go(params, key):
        def one(c, key):
            i = jax.random.randint(key, (256,), 0, len(x))
            step, held = opt.update(jax.grad(lambda p: optax.softmax_cross_entropy_with_integer_labels(says(p, x[i]), y[i]).mean())(c[0]), c[1])
            return (optax.apply_updates(c[0], step), held), None
        return jax.lax.scan(one, (params, opt.init(params)), jax.random.split(key, updates))[0][0]
    params, out = go(params, jax.random.key(seed + 1)), {}
    for n in sizes:
        a, b, right = sums(np.random.default_rng(10 ** 6 + seed), n, PROBLEMS)
        out[n] = float((np.asarray(says(params, see(a, b)).argmax(-1)) == right).all(1).mean())
    return out


# The calculations

def calculation(name, seed, how, times):
    make, small, _ = VERSIONS[name]
    f = program(make, small)
    t, out = steps.teach(f, compiled(f).draw(np.random.default_rng(seed), RUNS), seed, **OURS[how]), {}
    for k in times:
        try:
            off, wide = t.error(program(make, k * small), tests=PROBLEMS, seed=seed)
            out[k] = off / wide
        except ValueError as e:
            out[k] = None
    return out


def jobs(seeds, building):
    sizes, times = ((5, 20), (1, 5)) if building else (LONG, TIMES)
    for name in [n for n, (*_, large) in VERSIONS.items() if large]:
        for how in ("with the gradient", "without the gradient"):
            for seed in seeds:
                yield name, how, seed, lambda name=name, how=how, seed=seed: calculation(name, seed, how, times)
    for seed in seeds:
        for how in OURS:
            yield "add", how, seed, lambda how=how, seed=seed: ours(seed, how, sizes)
        for how, runs in READERS.items():
            yield "add", how, seed, lambda runs=runs, seed=seed: reader(seed, runs, sizes)


def show(rows):
    def table(rows, first, columns, cell):
        print(f"| {first} | " + " | ".join(columns.values()) + " |\n|---|" + "---:|" * len(columns))
        for key in dict.fromkeys((r["name"], r["how"]) for r in rows):
            mine = [r for r in rows if (r["name"], r["how"]) == key]
            print(f"| {', '.join(key) if first == 'Program' else key[1]} | " + " | ".join(cell([r["asked"].get(str(c)) for r in mine], c) for c in columns) + " |")
    add, rest = [r for r in rows if r["name"] == "add"], [r for r in rows if r["name"] != "add"]

    def share(v, n):
        if None in v or not v:
            return ""
        met = sum(x >= RIGHT for x in v)
        return f"{sum(v) / len(v):.1%} ({min(v):.1%} to {max(v):.1%}), {met} of {len(v)}"

    def error(v, k):
        there = [x for x in v if x is not None]
        met = sum(x <= ERROR for x in there)
        return f"{sum(there) / len(there):.4f} ({min(there):.4f} to {max(there):.4f}), {met} of {len(v)}" if there else f"stopped, 0 of {len(v)}"
    print(f"Addition, practised on {DIGITS} digits. Share of {PROBLEMS} problems with every digit right: mean (lowest to highest), trainings with at least {RIGHT:.0%}\n")
    table(add, "Student", {n: f"{n} digits" for n in LONG if any(str(n) in r["asked"] for r in add)}, share)
    print(f"\nCalculations. Error: mean (lowest to highest), trainings with at most {ERROR}\n")
    table(rest, "Program", {k: f"{k} times" if k > 1 else "Size taught" for k in TIMES if any(str(k) in r["asked"] for r in rest)}, error)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["run", "show"])
    p.add_argument("file")
    p.add_argument("--part", default="0/1")
    p.add_argument("--only", nargs="*")
    p.add_argument("--how", nargs="*")
    p.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    p.add_argument("--building", action="store_true")
    a = p.parse_args()
    if a.what == "show":
        show([json.loads(line) for line in open(a.file)])
    else:
        k, n = map(int, a.part.split("/"))
        done = {(r["name"], r["how"], r["seed"]) for r in map(json.loads, open(a.file))} if os.path.exists(a.file) else set()  # goes on where it stopped
        todo = [j for j in jobs(a.seeds, a.building) if (not a.only or j[0] in a.only) and (not a.how or j[1] in a.how)]
        for name, how, seed, work in todo[k::n]:
            if (name, how, seed) not in done:
                start = time.time()
                row = dict(name=name, how=how, seed=seed, asked=work(), seconds=None)
                with open(a.file, "a") as out:
                    print(json.dumps(row | dict(seconds=round(time.time() - start, 1))), file=out)
