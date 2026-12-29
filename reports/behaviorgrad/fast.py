"""The students of a whole study at once, on one device. The same training as many.fit(how="judge" or "copy"), without a step back to Python.

All programs lie in one table. A student is a list of the programs it trains on, so students with different programs fit in one batch.

    PYTHONPATH=. python reports/behaviorgrad/fast.py composition DATA OUT.jsonl     # or: many, long
"""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).parent))
import many
from many import FAMILIES, GAMES, ROWS, network, tools


def trainer(d, how, total, rate):
    """d: the table on the device. Returns train(seeds, firsts, counts, paths): firsts[s][:counts[s]] are the first states of the programs of student s."""
    import jax
    import jax.numpy as jnp
    import optax
    init, apply = network("turns" in d, half=True)
    look, play, _, best, first = tools(apply)
    lesson = best if how == "judge" else first
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(optax.cosine_decay_schedule(rate, total)))
    n = len(d["won"])
    useful = ~d["won"] & jnp.isfinite(d["far"])

    def draw(keys, among, amount):
        """For every key any of the marked states, all equally likely. among: how many are marked up to each state"""
        i = jax.vmap(lambda k: jax.random.randint(k, (amount,), 0, jnp.maximum(among[-1], 1)))(keys)
        return jnp.searchsorted(among, i.reshape(-1), side="right", method="scan_unrolled").reshape(i.shape)

    def round_(carry, key, firsts, count, path):
        params, held, book = carry
        a, b, c = jax.random.split(key, 3)
        if how == "judge":
            starts = firsts[jax.random.randint(a, (GAMES,), 0, count)]
            met = play(params, d, starts, b)[1][0].reshape(-1)
            fresh = jnp.zeros(n, bool).at[met].set(True) & useful
            book = book | fresh
        else:
            fresh = book = path
        among, latest = jnp.cumsum(book), jnp.cumsum(fresh)

        k, l = jnp.moveaxis(jax.vmap(jax.random.split)(jax.random.split(c, 40)), 1, 0)
        rows = jnp.concatenate([draw(k, latest, ROWS // 2), draw(l, among, ROWS // 2)], 1)  # all at once: a search in every update costs more than it finds

        def update(c, i):
            step, held = opt.update(jax.grad(lambda p: lesson(p, d, i).mean())(c[0]), c[1])
            return (optax.apply_updates(c[0], step), held), None
        (params, held), _ = jax.lax.scan(update, (params, held), rows)
        return (params, held, book), book.sum()

    def one(seed, firsts, count, path):
        key = jax.random.key(seed)
        params = init(key)
        go = lambda c, k: round_(c, k, firsts, count, path)
        (params, _, _), size = jax.lax.scan(go, (params, opt.init(params), jnp.zeros(n, bool)), jax.random.split(jax.random.fold_in(key, 1), total // 40))
        return params, size[-1]
    return jax.jit(jax.vmap(one))


def paths(table, programs):
    """For copying: the states on the one perfect game of each program, for every student"""
    import numpy as np
    first = np.sort(table["first"])
    owner = first[np.searchsorted(first, np.arange(len(table["won"])), side="right") - 1]
    return np.stack([np.isin(owner, f) & (table["one"] > 0) for f in programs])


def gather(folder, names):
    """Every program under these names in one table. Returns it, and where[side][name]: the first states of the programs"""
    parts = [(side, n, many.load(Path(folder) / side, n)) for side in ("train", "test") for n in names]
    table, where, at = many.join([d for *_, d in parts], [len(d["first"]) for *_, d in parts]), dict(train={}, test={}), 0
    for side, n, d in parts:
        where[side][n] = table["first"][at:at + len(d["first"])]
        at += len(d["first"])
    return table, where


def teach(table, d, students, how, total, rate):
    """students: (seed, programs) for each. Returns won[student, program] for every program there is, in the order of table["first"]"""
    import jax
    import jax.numpy as jnp
    import numpy as np
    most = max(len(p) for _, p in students)
    firsts = np.stack([np.resize(p, most) for _, p in students])
    path = paths(table, [p for _, p in students]) if how == "copy" else np.zeros((len(students), 1), bool)
    params, _ = trainer(d, how, total, rate)(jnp.array([s for s, _ in students]), jnp.asarray(firsts), jnp.array([len(p) for _, p in students]), jnp.asarray(path))
    assert all(bool(jnp.isfinite(v).all()) for v in jax.tree.leaves(params)), "a student fell apart"
    wins = tools(network("turns" in d, half=True)[1])[2]
    go = jax.jit(jax.vmap(lambda p, i: wins(p, d, i), (0, None)))
    i = table["first"]
    full = np.concatenate([i, np.repeat(i[:1], -len(i) % 256)])
    return np.concatenate([np.asarray(go(params, jnp.asarray(full[a:a + 256]))) for a in range(0, len(full), 256)], 1)[:, :len(i)]


def study(kind, folder, seeds=range(8)):
    """The arms and measures of many.py (many, long) or together.py (composition)"""
    import numpy as np
    import together
    names = FAMILIES if kind != "composition" else (*FAMILIES, *together.PAIRS, *together.ALTERED)
    table, where = gather(folder, names)
    d = many.put(table)
    jobs = {}
    for arm in together.ARMS if kind == "composition" else many.LONG if kind == "long" else [a for a in many.ARMS if a != "512, win"]:
        for s in seeds:
            if kind == "composition":
                own, setting = together.parts(arm, s), ("judge", together.UPDATES, together.RATE)
            else:
                how, amount, total = (*(many.ARMS | many.LONG)[arm], many.UPDATES)[:3]
                own = [(f, amount // 3 + (i < amount % 3)) for i, f in enumerate(f for f in FAMILIES if f != FAMILIES[s % 4])]
                setting = how, total, many.RATES[arm.removesuffix(", 4x")]
            jobs.setdefault(setting, []).append((arm, s, np.concatenate([where["train"][n][:k] for n, k in own])))
    place = {f: i for i, f in enumerate(table["first"])}
    for (how, total, rate), group in jobs.items():
        began = time.time()
        won = teach(table, d, [(s, p) for _, s, p in group], how, total, rate)
        seconds = round(time.time() - began, 1)
        for (arm, s, own), w in zip(group, won):
            score = lambda firsts: round(100 * float(w[[place[f] for f in firsts]].mean()), 1)
            each = {n: score(where["test"][n]) for n in names}
            mean = lambda ns: round(float(np.mean([each[n] for n in ns])), 1)
            r = dict(arm=arm, seed=s, rate=rate, trained=score(own), each=each, together=len(group), seconds=seconds)
            if kind == "composition":
                r |= dict(known=mean(FAMILIES), mixed=mean([p for p in together.PAIRS if p not in together.practice(s)]), new=mean(together.ALTERED))
            else:
                r |= dict(held_out=FAMILIES[s % 4], unseen=mean([f for f in FAMILIES if f != FAMILIES[s % 4]]), new=each[FAMILIES[s % 4]])
            yield r


if __name__ == "__main__":
    with open(sys.argv[3], "a") as out:
        for r in study(sys.argv[1], sys.argv[2]):
            out.write(json.dumps(r) + "\n")
