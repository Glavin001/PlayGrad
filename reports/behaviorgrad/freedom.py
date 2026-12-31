"""Do signals that leave the method open teach better than the author's own steps? The protocol is in docs/research/behaviorgrad.md.
Two students. One learns to join two stretches of a row into one, and nothing tells it what to remember about a stretch.
The other is an ordinary attention network that sees the whole row at once and has to find its own way. Run from the repository root:

    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/freedom.py ARM SEED [RATE]
    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/freedom.py --study OUT.jsonl [ARMS]
    python reports/behaviorgrad/freedom.py --table OUT.jsonl
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import random
import statistics
import subprocess
import sys
import time

ROWS, LONGEST, UPDATES, WIDTH = 256, 8, 6000, 32
ROW, LAYERS, FEWER = 16, 4, 2000  # attention
ARMS = {  # in which order the student reads, and what it is told
    "in order, answers": ("order", ()), "in order, author's steps": ("order", ("facts",)),
    "any order, answers": ("any", ()), "any order, slopes": ("any", ("slopes",)), "any order, facts": ("any", ("facts",)), "any order, both": ("any", ("facts", "slopes")),
    "attention, answers": ("attention", ()), "attention, slopes": ("attention", ("slopes",)), "attention, facts": ("attention", ("facts",)), "attention, facts on the author's schedule": ("attention", ("schedule",))}
RATES = {"in order, answers": .01, "in order, author's steps": .01, "any order, answers": .01, "any order, slopes": 3e-3, "any order, facts": .01, "any order, both": .01}  # tuned on seeds 100 and 101


def plan(n, how, rng=None):
    """Which two pieces to join, step by step. Pieces 0 to n-1 are the single changes, piece n+j is the result of step j."""
    pieces, steps = list(range(n)), []
    while len(pieces) > 1:
        if how == "even":  # all neighbours at once: log2(n) rounds
            pairs = list(range(0, len(pieces) - 1, 2))
            new = []
            for i in pairs:
                steps.append((pieces[i], pieces[i + 1]))
                new.append(n + len(steps) - 1)
            pieces = new + pieces[2 * len(pairs):]
            continue
        i = 0 if how == "order" else rng.randrange(len(pieces) - 1)
        steps.append((pieces[i], pieces[i + 1]))
        pieces[i:i + 2] = [n + len(steps) - 1]
    return steps


def spans(n, steps):
    at = [(i, i + 1) for i in range(n)]
    for a, b in steps:
        at.append((at[a][0], at[b][1]))
    return at


def facts(x, at):
    """stock and low after running the rule on each stretch alone, for all rows at once"""
    import numpy as np
    sums = np.concatenate([np.zeros((len(x), 1)), x.cumsum(1)], 1)
    return np.stack([np.stack([sums[:, b] - sums[:, a], (sums[:, a:b + 1] - sums[:, a:a + 1]).min(1)], -1) for a, b in at], 1)


def slopes(x):
    """-1 for every change up to the lowest point, 0 after it. No slope is taught where two lowest points tie."""
    import numpy as np
    sums = np.concatenate([np.zeros((len(x), 1)), x.cumsum(1)], 1)
    low = sums.argmin(1)
    clear = (sums == sums.min(1, keepdims=True)).sum(1) == 1
    return -(np.arange(x.shape[1]) < low[:, None]).astype(float), clear.astype(float)


def check():
    """The fast labels above have to be exactly what the language derives from the program."""
    import numpy as np
    import behaviorgrad as bg
    from behaviorgrad.programs.planning import reserve
    assert bg.meaning(reserve).facts == ["stock", "low"] and bg.meaning(reserve).enough
    rng = random.Random(0)
    for n in (1, 3, 8):
        for _ in range(60):
            row = [rng.randint(-5, 5) for _ in range(n)]
            x = np.array([row], float)
            assert tuple(facts(x, [(0, n)])[0, 0]) == tuple(dict(bg.trace(reserve, change=row).steps)[k] for k in ("stock", "low"))
            got, clear = slopes(x)
            real = [bg.slope(reserve, f"change[{i}]", change=row) for i in range(n)]
            assert clear[0] == all(s.kind == "smooth" for s in real) and (not clear[0] or [s.left for s in real] == list(got[0]))


def run(arm, seed, rate=None):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax

    check()
    order, told = ARMS[arm]
    if order == "attention":
        return attend(arm, seed, rate or RATES[arm], told)
    rng, draw, key, began = random.Random(seed), np.random.default_rng(seed), jax.random.key(seed), time.time()

    def dense(key, a, c, scale=1.): return jax.random.normal(key, (a, c)) * scale / math.sqrt(a), jnp.zeros(c)
    def put(p, x): return x @ p[0] + p[1]
    k = jax.random.split(key, 6)
    params = dict(one=dense(k[0], 2, WIDTH), wide=dense(k[1], 2 * WIDTH, 128), back=dense(k[2], 128, WIDTH), skip=dense(k[3], 2 * WIDTH, WIDTH), answer=dense(k[4], WIDTH, 1, .1), facts=dense(k[5], WIDTH, 2, .1))

    def pieces(p, x, steps):
        """What the student remembers about every piece. x: rows by changes"""
        n = x.shape[1]
        single = put(p["one"], jnp.stack([x / 5, jax.nn.relu(-x) / 5], -1))
        held = jnp.concatenate([jnp.moveaxis(single, 1, 0), jnp.zeros((n - 1, len(x), WIDTH))])
        def go(held, at):
            j, (a, b) = at
            two = jnp.concatenate([held[a], held[b]], -1)
            return held.at[n + j].set(put(p["skip"], two) + put(p["back"], jax.nn.relu(put(p["wide"], two)))), None
        return jax.lax.scan(go, held, (jnp.arange(n - 1), (steps[:, 0], steps[:, 1])))[0]

    def answer(p, x, steps): return 5 * put(p["answer"], pieces(p, x, steps)[-1])[:, 0]

    def loss(p, x, steps, right, true, slope, clear):
        held = pieces(p, x, steps)
        out = optax.huber_loss(put(p["answer"], held[-1])[:, 0], right / 5).mean()
        if "facts" in told:
            out += optax.huber_loss(jnp.moveaxis(put(p["facts"], held), 0, 1), true / 5).mean()
        if "slopes" in told:
            got = jax.grad(lambda x: answer(p, x, steps).sum())(x)
            out += (((got - slope) ** 2).mean(1) * clear).mean()
        return out
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(optax.cosine_decay_schedule(rate or RATES[arm], UPDATES)))
    held = opt.init(params)

    @jax.jit
    def update(params, held, *batch):
        step, held = opt.update(jax.grad(loss)(params, *batch), held)
        return optax.apply_updates(params, step), held
    for _ in range(UPDATES):
        n = rng.randint(2, LONGEST)
        x = draw.integers(-5, 6, (ROWS, n)).astype(float)
        steps = plan(n, order, rng)
        true = facts(x, spans(n, steps))
        params, held = update(params, held, x, np.array(steps), -true[:, -1, 1], true, *slopes(x))

    test, quick = np.random.default_rng(12345), jax.jit(answer)
    out = {}
    for n in (8, 32, 128):
        x = test.integers(-5, 6, (1000, n)).astype(float)
        right = -facts(x, [(0, n)])[:, 0, 1]
        for how in ("order", "even"):
            out[f"{how} {n}"] = round(100 * float((abs(np.asarray(quick(params, x, np.array(plan(n, how)))) - right) < .5).mean()), 1)
    return dict(arm=arm, seed=seed, rate=rate or RATES[arm], **out, seconds=round(time.time() - began))


def attend(arm, seed, rate, told, width=64, heads=4):
    """facts: the last layer has to know stock and low after every change. schedule: layer l already has to know them for the first l/LAYERS of the row,
    and has to hold the state of the loop as it stands at that moment. The facts are the same. Only the schedule is the author's."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    draw, key, began = np.random.default_rng(seed), jax.random.key(seed), time.time()

    def dense(key, a, c, scale=1.): return jax.random.normal(key, (a, c)) * scale / math.sqrt(a), jnp.zeros(c)
    def put(p, x): return x @ p[0] + p[1]
    def level(x): return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-5)
    k = iter(jax.random.split(key, 8 + 4 * LAYERS))
    params = dict(one=dense(next(k), 2, width), place=jax.random.normal(next(k), (ROW, width)) * .3, answer=dense(next(k), width, 1, .1), facts=[dense(next(k), width, 2, .1) for _ in range(LAYERS)],
                  layers=[dict(ask=dense(next(k), width, 3 * width), out=dense(next(k), width, width, .5), wide=dense(next(k), width, 4 * width), back=dense(next(k), 4 * width, width, .5)) for _ in range(LAYERS)])

    def layers(p, x):
        h, out = put(p["one"], jnp.stack([x / 5, jax.nn.relu(-x) / 5], -1)) + p["place"], []
        for q in p["layers"]:
            a, b, c = (v.reshape(*v.shape[:-1], heads, -1) for v in jnp.split(put(q["ask"], level(h)), 3, -1))
            look = jax.nn.softmax(jnp.einsum("bihd,bjhd->bhij", a, b) / math.sqrt(width // heads), -1)
            h = h + put(q["out"], jnp.einsum("bhij,bjhd->bihd", look, c).reshape(h.shape))
            h = h + put(q["back"], jax.nn.relu(put(q["wide"], level(h))))
            out.append(h)
        return out

    def answer(p, x): return 5 * put(p["answer"], layers(p, x)[-1][:, -1])[:, 0]

    def loss(p, x, right, true, slope, clear):
        hs = layers(p, x)
        out = optax.huber_loss(put(p["answer"], hs[-1][:, -1])[:, 0], right / 5).mean()
        if "facts" in told:
            out += optax.huber_loss(put(p["facts"][-1], hs[-1]), true / 5).mean()
        if "schedule" in told:
            for l, h in enumerate(hs):
                now = jnp.minimum(jnp.arange(ROW), (l + 1) * ROW // LAYERS - 1)
                out += optax.huber_loss(put(p["facts"][l], h), true[:, now] / 5).mean() / LAYERS
        if "slopes" in told:
            got = jax.grad(lambda x: answer(p, x).sum())(x)
            out += (((got - slope) ** 2).mean(1) * clear).mean()
        return out
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(optax.cosine_decay_schedule(rate, FEWER)))
    held = opt.init(params)

    @jax.jit
    def update(params, held, *batch):
        step, held = opt.update(jax.grad(loss)(params, *batch), held)
        return optax.apply_updates(params, step), held
    at = [(0, i + 1) for i in range(ROW)]
    for _ in range(FEWER):
        x = draw.integers(-5, 6, (ROWS // 2, ROW)).astype(float)
        true = facts(x, at)
        params, held = update(params, held, x, -true[:, -1, 1], true, *slopes(x))
    x = np.random.default_rng(12345).integers(-5, 6, (4000, ROW)).astype(float)
    right, got = -facts(x, [(0, ROW)])[:, 0, 1], np.asarray(jax.jit(answer)(params, x))
    return dict(arm=arm, seed=seed, rate=rate, right=round(100 * float((abs(got - right) < .5).mean()), 1), off=round(float(abs(got - right).mean()), 3), seconds=round(time.time() - began))


def one(job): return subprocess.run([sys.executable, __file__, job[0], str(job[1])], stdout=subprocess.PIPE, text=True, check=True).stdout


def study(path, arms=()):
    with open(path, "a") as out, ThreadPoolExecutor(4) as pool:
        for line in pool.map(one, [(a, s) for s in range(10) for a in arms or ARMS]):
            out.write(line)
            out.flush()


def gap(a, b, key):
    """Mean difference between two arms with its paired 95% interval"""
    d = [key(a[s]) - key(b[s]) for s in a if s in b]
    half = 2.262 * statistics.stdev(d) / math.sqrt(len(d))  # ten seeds
    assert len(d) == 10
    return f"{statistics.mean(d):+.1f} ({statistics.mean(d) - half:+.1f} to {statistics.mean(d) + half:+.1f})"


def table(path):
    arms = {}
    for line in open(path):
        r = json.loads(line)
        arms.setdefault(r["arm"], {})[r["seed"]] = r
    def show(name): return lambda by: f"{statistics.mean(r[name] for r in by.values()):.1f} ({min(r[name] for r in by.values()):.0f} to {max(r[name] for r in by.values()):.0f})"
    names = [f"{how} {n}" for n in (8, 32, 128) for how in ("order", "even")]
    print("| Taught | " + " | ".join(f"{n.split()[1]}, {'one by one' if n.startswith('order') else 'in parallel'}" for n in names) + " |\n|---|" + "---:|" * len(names))
    for arm in ARMS:
        if arm in arms and not arm.startswith("attention"):
            print(f"| {arm} | " + " | ".join(show(n)(arms[arm]) for n in names) + " |")
    if any(arm.startswith("attention") for arm in arms):
        print("\n| Taught | Exactly right | Mean error |\n|---|---:|---:|")
    for arm in ARMS:
        if arm in arms and arm.startswith("attention"):
            print(f"| {arm} | {show('right')(arms[arm])} | {statistics.mean(r['off'] for r in arms[arm].values()):.2f} |")
    print("\n| Comparison | Points (95% interval) |\n|---|---|")
    best, right = lambda r: max(r["order 128"], r["even 128"]), lambda r: r["right"]
    for a, b, key in (("any order, facts", "in order, author's steps", best), ("any order, answers", "in order, answers", best), ("any order, slopes", "any order, answers", best), ("any order, facts", "any order, answers", best),
                      ("any order, both", "any order, facts", best), ("attention, slopes", "attention, answers", right), ("attention, facts", "attention, answers", right), ("attention, facts", "attention, facts on the author's schedule", right)):
        if a in arms and b in arms:
            print(f"| {a}, against {b} | {gap(arms[a], arms[b], key)} |")


if __name__ == "__main__":
    if sys.argv[1] == "--study":
        study(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "--table":
        table(sys.argv[2])
    else:
        print(json.dumps(run(sys.argv[1], int(sys.argv[2]), *map(float, sys.argv[3:4]))))
