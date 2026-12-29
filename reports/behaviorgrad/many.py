"""Does a student that learns many programs understand a new one? Protocol and results: docs/research/many-programs.md. From the repository root:

    PYTHONPATH=. python reports/behaviorgrad/many.py --make FAMILY OUT.npz AMOUNT SEED [OTHER.npz]     # write and solve programs, none that is in OTHER
    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/many.py DATA ARM SEED [RATE]
    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/many.py --study DATA OUT.jsonl
    python reports/behaviorgrad/many.py --table OUT.jsonl
    PYTHONPATH=. python reports/behaviorgrad/many.py --untaught DATA     # what simple habits win without any learning
"""
from collections import Counter
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

FAMILIES = "resources", "jugs", "switches", "registers"
FIELDS, OPTIONS, STATES = 7, 12, 200
UPDATES, ROWS, GAMES, WIDTH, ROUNDS, HORIZON = 1600, 128, 64, 48, 6, 30
ARMS = {"8 programs": ("judge", 8), "64 programs": ("judge", 64), "512 programs": ("judge", 512), "512, copy": ("copy", 512), "512, win": ("win", 512)}
LONG = {"512 programs, 4x": ("judge", 512, 4 * UPDATES), "512, copy, 4x": ("copy", 512, 4 * UPDATES)}  # the second round
RATES = {'8 programs': 0.001, '512 programs': 0.003, '512, copy': 0.003, '64 programs': 0.001, '512, win': 0.001}  # tuned on seeds 100 and 101


# Programs, written by chance in the language itself

def _program(fields, acts, goal):
    import behaviorgrad as bg
    space = dict(fields)
    for i, act in enumerate(acts):
        space[f"act{i}"] = bg.action(act)
    return type("Made", (bg.Game,), space | dict(goal=goal))


def resources(r):
    """Turn some things into others. Room is limited, and what is used up is gone."""
    import behaviorgrad as bg
    names, acts = [f"q{i}" for i in range(r.randint(3, 6))], []

    def recipe(need, give):
        def act(s):
            for k, v in need.items(): bg.need(getattr(s, k) >= v)
            for k, v in give.items(): bg.need(getattr(s, k) + v <= 6)
            for k, v in need.items(): setattr(s, k, getattr(s, k) - v)
            for k, v in give.items(): setattr(s, k, getattr(s, k) + v)
        return act
    for _ in range(r.randint(3, 6)):
        need = {k: r.randint(1, 2) for k in r.sample(names, r.randint(1, 2))}
        acts.append(recipe(need, {r.choice([k for k in names if k not in need]): r.randint(1, 3)}))
    want = {k: r.randint(1, 4) for k in r.sample(names, r.randint(1, 2))}
    return _program({k: bg.Count(0, 6, start=r.choice([0, 0, 1, 2, 3])) for k in names}, acts, lambda s: sum(bg.max(0, v - getattr(s, k)) for k, v in want.items()) <= 0)


def jugs(r):
    """Fill, empty and pour until one jug holds exactly so much."""
    import behaviorgrad as bg
    size = {f"q{i}": r.randint(2, 9) for i in range(r.randint(2, 3))}

    def fill(k):
        def act(s): bg.need(getattr(s, k) < size[k]); setattr(s, k, size[k])
        return act

    def empty(k):
        def act(s): bg.need(getattr(s, k) > 0); setattr(s, k, 0)
        return act

    def pour(a, b):
        def act(s):
            moved = bg.min(getattr(s, a), size[b] - getattr(s, b))
            bg.need(moved > 0)
            setattr(s, a, getattr(s, a) - moved)
            setattr(s, b, getattr(s, b) + moved)
        return act
    acts = [f(k) for k in size for f in (fill, empty)] + [pour(a, b) for a in size for b in size if a != b]
    goal, amount = r.choice(list(size)), r.randint(1, max(size.values()))
    return _program({k: bg.Count(0, v, start=r.choice([0, r.randint(0, v)])) for k, v in size.items()}, acts, lambda s: getattr(s, goal) == amount)


def switches(r):
    """Every button flips some lamps, and may need another lamp to be on. All of them have to shine."""
    import behaviorgrad as bg
    names = [f"q{i}" for i in range(r.randint(4, 7))]

    def button(hit, lock):
        def act(s):
            if lock: bg.need(getattr(s, lock) >= 1)
            for k in hit: setattr(s, k, 1 - getattr(s, k))
        return act
    acts = [button(r.sample(names, r.randint(1, 3)), r.choice([None, *names])) for _ in names]
    return _program({k: bg.Flag(start=bool(r.getrandbits(1))) for k in names}, acts, lambda s: sum(getattr(s, k) for k in names) >= len(names))


def registers(r):
    """A tiny calculator: a few instructions, and numbers to arrive at."""
    import behaviorgrad as bg
    names = [f"q{i}" for i in range(r.randint(2, 3))]
    does = dict(add=lambda x, y: x + y, double=lambda x, y: 2 * x, less=lambda x, y: x - y, up=lambda x, y: x + 1, down=lambda x, y: x - 1)

    def instruction(a, b, do):
        def act(s):
            v = do(getattr(s, a), getattr(s, b))
            bg.need(v <= 15)
            bg.need(v >= 0)
            setattr(s, a, v)
        return act
    acts = [instruction(r.choice(names), r.choice(names), does[r.choice(list(does))]) for _ in range(r.randint(3, 5))]
    want = {k: r.randint(0, 15) for k in names[:r.randint(1, 2)]}
    return _program({k: bg.Count(0, 15, start=r.randint(0, 5)) for k in names}, acts, lambda s: sum(bg.abs(getattr(s, k) - v) for k, v in want.items()) <= 0)


def chance(pick, to, won, limit):
    """The chance to win from the first state when every turn takes one of the picked options at random"""
    import numpy as np
    odds, at = pick / np.maximum(pick.sum(1, keepdims=True), 1), np.eye(len(won))[0]
    over = won | ~pick.any(1)
    for _ in range(int(limit)):
        new = at * over
        np.add.at(new, to.reshape(-1), ((at * ~over)[:, None] * odds).reshape(-1))
        at = new
    assert abs(at.sum() - 1) < 1e-6
    return at[won].sum()


def habits(options, open_):
    """Two ways to play without any thought: any allowed option, and whatever gets closest to the goal right away"""
    import numpy as np
    may = open_ & (options[..., 0] > 0)
    after = np.where(may, options[..., 2], np.inf)
    return may, may & (after <= after.min(1, keepdims=True))


def make(family, path, amount, seed, other=None, source=None, turns=False):
    """Programs that need at least 4 moves and are rarely won without thought, each a different one, solved and read by the language.
    source(chance) -> (program, less): every program in less lacks a part, and has to be harder or impossible to win."""
    import numpy as np
    import behaviorgrad as bg
    from behaviorgrad.reading import OPTION, PAIR, QUANTITY, Reader
    r, seen, tried, began = random.Random(f"{family} {seed}"), set(), 0, time.time()
    out = {k: [] for k in ("quantities", "options", "pairs", "next", "after", "open", "won", "first", "far", "one", *["turns"] * turns)}
    count = 0
    seen |= {str(n) for n in np.load(other)["names"]} if other else set()
    names = []
    while len(out["first"]) < amount:
        tried += 1
        program, less = source(r) if source else (globals()[family](r), [])
        try:
            sol = bg.solve(program, most=STATES)
        except bg.TooLarge:
            continue
        n, moves = len(sol.states), len(sol.task.moves)
        if moves > OPTIONS or not 4 <= sol.far[0] < math.inf:
            continue
        nxt = np.array([[to[0][2] for to in line] if line else [i] * moves for i, line in enumerate(sol.next)])
        won = np.array([s.stage == bg.WIN for s in sol.states])
        luck = chance(np.ones_like(nxt, bool), nxt, won, 2 * sol.far[0])
        name = str((n, sol.far[0], sorted(Counter(sol.far).items()), sorted(sol.states[0].dict().values()), round(float(luck), 9)))
        if luck > .2 or name in seen:  # the same program under other names counts once
            continue
        seen.add(name)
        if any(bg.solve(p, most=STATES).far[0] <= sol.far[0] for p in less):
            continue
        read = Reader(sol.task)
        said = [read(s) for s, w in zip(sol.states, won) if not w]
        q, o, p = np.zeros((n, FIELDS, QUANTITY)), np.zeros((n, OPTIONS, OPTION)), np.zeros((n, OPTIONS, FIELDS, PAIR))
        f = len(sol.task.fields)
        q[~won, :f], o[~won, :moves], p[~won, :moves, :f] = [x[0] for x in said], [x[1] for x in said], [x[2] for x in said]
        if max(chance(pick[:, :moves], nxt, won, 2 * sol.far[0]) for pick in habits(o, np.arange(OPTIONS) < moves)) > .2:
            continue
        names.append(name)
        after = np.full((n, OPTIONS), np.inf)
        after[:, :moves] = [[sol._after(to) for to in line] if line else [0] * moves for line in sol.next]
        to = np.tile(np.arange(n)[:, None], (1, OPTIONS))
        to[:, :moves] = nxt
        one = np.zeros(n)  # on the way of the one perfect game
        i = 0
        while not won[i]:
            one[i], i = 1, nxt[i, int(after[i].argmin())]
        extra = {}
        if turns:
            extra["turns"] = np.zeros((n, OPTIONS, FIELDS, FIELDS, 2))
            extra["turns"][~won, :moves, :f, :f] = [read.turns(s) for s, w in zip(sol.states, won) if not w]
        for k, v in dict(quantities=q, options=o, pairs=p, next=to + count, after=after, open=np.arange(OPTIONS) < moves, won=won, far=sol.far, one=one, **extra).items():
            out[k].append(np.broadcast_to(v, (n, OPTIONS)) if k == "open" else v)
        out["first"].append(count)
        count += n
    first = np.array(out.pop("first"))
    data = {k: np.concatenate(v) for k, v in out.items()}
    np.savez(path, first=first, names=np.array(names), **{k: v.astype(np.float16 if v.dtype.kind == "f" else v.dtype) for k, v in data.items()})
    far = data["far"][first]
    print(f"{family}: {amount} programs from {tried} tries, {count} states, {statistics.median(far):.0f} moves in the middle and {max(far):.0f} at most, {time.time() - began:.0f} s", flush=True)


# The student

def network(turns=False):
    """Quantities and options tell each other about themselves, over and over with the same weights. Any number of either fits, in any order.
    turns: it also reads how the result of an option turns with each quantity, and hears from those quantities along it."""
    import jax
    import jax.numpy as jnp
    from behaviorgrad.reading import OPTION, PAIR, QUANTITY

    def dense(key, a, c, scale=1.): return jax.random.normal(key, (a, c)) * scale / math.sqrt(a), jnp.zeros(c)
    def put(p, x): return x @ p[0] + p[1]
    def level(x): return (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)  # also for rows that are empty

    def init(key):
        k, w = jax.random.split(key, 10), WIDTH
        return dict(q=dense(k[0], QUANTITY, w), o=dense(k[1], OPTION, w), p=dense(k[2], PAIR, 2 * w), fq=dense(k[3], w, 2 * w, .6), fo=dense(k[4], w, 2 * w, .6),
                    qa=dense(k[5], 2 * w, 2 * w), qb=dense(k[6], 2 * w, w, .5), oa=dense(k[7], 2 * w, 2 * w), ob=dense(k[8], 2 * w, w, .5),
                    score=dense(k[9], w, 1, .01), value=dense(k[9], w, 1, .01)) | (dict(own=dense(k[2], 4, 2 * w), up=dense(k[3], w, 2 * w, .6), down=dense(k[4], w, 2 * w, .6)) if turns else {})

    def apply(p, x):
        """x: a batch of moments. Returns a score for every option, and one number for the moment"""
        there, open_ = (x["quantities"][..., -1:] != 0) | (jnp.abs(x["pairs"]).sum((1, 3))[..., None] > 0) | (x["quantities"][..., 4:5] > 0), x["open"][..., None]
        q, o, e = put(p["q"], x["quantities"]) * there, put(p["o"], x["options"]) * open_, put(p["p"], x["pairs"])
        both = (there[:, None] & open_[:, :, None]).astype(jnp.float32)
        if turns:  # [moment, option, quantity, other, up or down]
            own = jnp.diagonal(x["turns"], axis1=2, axis2=3).swapaxes(2, 3)
            e = e + put(p["own"], jnp.concatenate([own, x["turns"].sum(3) - own], -1))
        for _ in range(ROUNDS):
            heard = sum(jnp.einsum("boji,biw->bojw", x["turns"][..., c], put(p[k], level(q)) * there) for c, k in enumerate(("up", "down"))) if turns else 0
            to_o, to_q = jnp.split(jax.nn.relu(e + heard + put(p["fq"], level(q))[:, None] + put(p["fo"], level(o))[:, :, None]) * both, 2, -1)
            to_o, to_q = to_o.sum(2), to_q.sum(1)
            o = o + put(p["ob"], jax.nn.relu(put(p["oa"], jnp.concatenate([level(o), to_o], -1))))
            q = q + put(p["qb"], jax.nn.relu(put(p["qa"], jnp.concatenate([level(q), to_q], -1))))
        return jnp.where(x["open"], put(p["score"], level(o))[..., 0], -1e9), put(p["value"], (level(o) * open_).sum(1) / open_.sum(1))[..., 0]
    return init, apply


def load(folder, family):
    import numpy as np
    return {k: v for k, v in np.load(Path(folder) / f"{family}.npz").items() if k != "names"}


def join(parts, amounts):
    """The first so many programs of each family as one table"""
    import numpy as np
    out, firsts, count = {}, [], 0
    for d, n in zip(parts, amounts):
        end = d["first"][n] if n < len(d["first"]) else len(d["won"])
        firsts.append(d["first"][:n] + count)
        for k, v in d.items():
            if k != "first":
                out.setdefault(k, []).append(v[:end] + count if k == "next" else v[:end])
        count += end
    return {k: np.concatenate(v) for k, v in out.items()} | dict(first=np.concatenate(firsts))


def tools(apply):
    import jax
    import jax.numpy as jnp
    def look(d, i): return {k: d[k][i].astype(jnp.float32) if k != "open" else d[k][i] for k in ("quantities", "options", "pairs", "open", "turns") if k in d}

    @jax.jit
    def play(params, d, i, key):
        """Games with the student's own odds"""
        def go(i, key):
            scores, value = apply(params, look(d, i))
            m = jax.random.categorical(key, scores)
            return d["next"][i, m], (i, m, jax.nn.log_softmax(scores)[jnp.arange(len(i)), m], value)
        return jax.lax.scan(go, i, jax.random.split(key, HORIZON))

    @jax.jit
    def wins(params, d, i):
        """Its favourite moves, at most twice as many as needed"""
        limit = 2 * d["far"][i].astype(jnp.float32)
        def go(i, _):
            i = d["next"][i, apply(params, look(d, i))[0].argmax(1)]
            return i, d["won"][i]
        won = jax.lax.scan(go, i, None, 40)[1]
        return (won & (jnp.arange(1, 41)[:, None] <= limit)).any(0)

    def best(params, d, i):
        """The odds of any best move. All of them are equally right"""
        after = d["after"][i].astype(jnp.float32)
        odds = jax.nn.log_softmax(apply(params, look(d, i))[0])
        return -jax.nn.logsumexp(jnp.where(after <= after.min(1, keepdims=True) + 1e-6, odds, -jnp.inf), 1)

    def first(params, d, i):
        """The odds of the one move in the perfect game"""
        return -jax.nn.log_softmax(apply(params, look(d, i))[0])[jnp.arange(len(i)), d["after"][i].astype(jnp.float32).argmin(1)]
    return look, play, wins, best, first


def share(wins, params, d, most=256):
    """In parts of one size, so that it compiles once"""
    import numpy as np
    i = d["first"]
    full = np.concatenate([i, np.repeat(i[:1], -len(i) % most)])
    return np.concatenate([np.asarray(wins(params, d, full[a:a + most])) for a in range(0, len(full), most)])[:len(i)]


def put(d):
    import jax.numpy as jnp
    return {k: jnp.asarray(v) for k, v in d.items()} | dict(first=d["first"])


def fit(train, how, total, rate, seed):
    """Teach one student all these programs. Returns it, and the moves it played"""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    d = put(train)
    init, apply = network()
    look, play, _, best, first = tools(apply)
    key, draw = jax.random.key(seed), np.random.default_rng(seed)
    params = init(key)
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(optax.cosine_decay_schedule(rate, total)))
    held, moves, updates = opt.init(params), 0, 0

    @jax.jit
    def learn(params, held, d, i):
        grad = jax.grad(lambda p: (best if how == "judge" else first)(p, d, i).mean())(params)
        step, held = opt.update(grad, held)
        return optax.apply_updates(params, step), held

    def ppo(params, d, i, m, old, gain, goal, live):
        scores, value = apply(params, look(d, i))
        logp = jax.nn.log_softmax(scores)
        ratio = jnp.exp(logp[jnp.arange(len(m)), m] - old)
        policy = -jnp.minimum(ratio * gain, jnp.clip(ratio, .8, 1.2) * gain)
        spread = -(jnp.exp(logp) * jnp.where(d["open"][i], logp, 0)).sum(1)
        return ((policy + .5 * (value - goal) ** 2 - .01 * spread) * live).sum() / (live.sum() + 1)

    @jax.jit
    def reward(params, held, d, order, *data):
        def go(c, at):
            step, held = opt.update(jax.grad(ppo)(c[0], d, *(v[at] for v in data)), c[1])
            return (optax.apply_updates(c[0], step), held), None
        return jax.lax.scan(go, (params, held), order)[0]
    book = np.flatnonzero(train["one"]) if how == "copy" else np.zeros(0, int)
    while updates < total:
        starts = d["first"][draw.integers(0, len(d["first"]), GAMES)]
        if how == "copy":
            for _ in range(40):
                params, held = learn(params, held, d, draw.choice(book, ROWS))
            updates += 40
            continue
        key, k = jax.random.split(key)
        end, (i, m, old, value) = play(params, d, starts, k)
        i_, live = np.asarray(i), ~train["won"][np.asarray(i)]
        moves += int(live.sum())
        if how == "judge":  # every state it met that can still be won, each once
            met = np.unique(i_[live])
            book = np.union1d(book, met[np.isfinite(train["far"][met])])
            fresh = met[np.isfinite(train["far"][met])]
            for _ in range(40):
                params, held = learn(params, held, d, np.concatenate([draw.choice(fresh, ROWS // 2), draw.choice(book, ROWS // 2)]))
            updates += 40
            continue
        value, over = np.asarray(value) * live, np.asarray(end)
        paid = train["won"][np.concatenate([i_[1:], over[None]])] * live * 1.
        last = np.asarray(apply(params, look(d, end))[1]) * ~train["won"][over]
        nxt, gain, run_ = np.concatenate([value[1:], last[None]]), np.zeros_like(value), 0.
        for t in reversed(range(HORIZON)):
            run_ = (paid[t] + .97 * nxt[t] - value[t] + .97 * .95 * run_) * live[t]
            gain[t] = run_
        goal = gain + value
        gain = (gain - gain[live].mean()) / (gain[live].std() + 1e-6)
        order = np.concatenate([draw.permutation(GAMES * HORIZON)[:15 * ROWS].reshape(15, ROWS) for _ in range(4)])[:40]
        params, held = reward(params, held, d, order, *(jnp.asarray(np.asarray(v).reshape(-1)) for v in (i_, m, old, gain, goal, live * 1.)))
        updates += 40
    assert all(bool(jnp.isfinite(v).all()) for v in jax.tree.leaves(params)), "the student fell apart"
    return params, moves


def run(folder, arm, seed, rate=None):
    import jax
    how, amount, total = (*(ARMS | LONG)[arm], UPDATES)[:3]
    rate, began = rate or RATES[arm.removesuffix(", 4x")], time.time()
    held_out = FAMILIES[seed % 4]
    train = join([load(Path(folder) / "train", f) for f in FAMILIES if f != held_out], [amount // 3 + (i < amount % 3) for i in range(3)])
    known, new = [load(Path(folder) / "test", f) for f in FAMILIES if f != held_out], load(Path(folder) / "test", held_out)
    params, moves = fit(train, how, total, rate, seed)
    init, apply = network()
    wins = tools(apply)[2]
    result = dict(arm=arm, seed=seed, rate=rate, held_out=held_out, trained=round(100 * float(share(wins, params, put(train)).mean()), 1),
                  unseen=round(100 * statistics.mean(float(share(wins, params, put(k)).mean()) for k in known), 1), new=round(100 * float(share(wins, params, put(new)).mean()), 1), moves=moves)
    if arm.startswith("512 programs") and seed < 100:  # not while tuning
        result["untrained"] = round(100 * float(share(wins, init(jax.random.key(seed + 1000)), put(new)).mean()), 1)
        result["adapt"] = {name: adapt(p, new, tools(apply)) for name, p in (("from many", params), ("from scratch", init(jax.random.key(seed + 1000))))}
    return result | dict(seconds=round(time.time() - began))


def adapt(params, data, kit, programs=16, most=100, every=5):
    """Teach one program of the new family at a time. Updates until its favourite moves win. most + every: not within the limit"""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    _, play, wins, best, _ = kit
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(1e-3))
    d = {k: jnp.asarray(v) for k, v in data.items()}

    @jax.jit
    def learn(params, held, i):
        step, held = opt.update(jax.grad(lambda p: best(p, d, i).mean())(params), held)
        return optax.apply_updates(params, step), held
    out = []
    for n in range(programs):
        mine, held, draw, key = params, opt.init(params), np.random.default_rng(n), jax.random.key(n)
        start, book = np.repeat(data["first"][n], 8), np.zeros(0, int)
        for done in range(0, most + every, every):
            if bool(wins(mine, d, start[:1])[0]) or done == most:
                break
            key, k = jax.random.split(key)
            met = np.unique(np.asarray(play(mine, d, start, k)[1][0]))
            book = np.union1d(book, met[~data["won"][met] & np.isfinite(data["far"][met])]).astype(int)
            for _ in range(every):
                mine, held = learn(mine, held, draw.choice(book, 32))
        else:
            done = most + every
        out.append(done if bool(wins(mine, d, start[:1])[0]) else most + every)
    return out


def untaught(folder, families=FAMILIES):
    """The chance to win within twice the fewest moves: by any allowed option, and by whatever gets closest to the goal right away"""
    import numpy as np
    print("| Test programs | Any allowed move | Closest to the goal at once |\n|---|---:|---:|")
    for family in families:
        d, cells = load(Path(folder) / "test", family), []
        for pick in habits(d["options"], d["open"]):
            cells.append(f"{100 * np.mean([chance(pick[a:b], d['next'][a:b] - a, d['won'][a:b], 2 * d['far'][a]) for a, b in zip(d['first'], [*d['first'][1:], len(d['won'])])]):.0f}")
        print(f"| {family} | " + " | ".join(cells) + " |")


def study(folder, path, arms=(), seeds=range(8), script=__file__):
    jobs, running, free = [(a, s) for s in seeds for a in arms or ARMS], [], list(range(4))  # one core for each
    with open(path, "a") as out:
        while jobs or running:
            while jobs and len(running) < 4:
                a, s = jobs.pop(0)
                running.append(subprocess.Popen(["taskset", "-c", str(free.pop()), sys.executable, script, folder, a, str(s)], stdout=subprocess.PIPE, text=True))
            done = next((p for p in running if p.poll() is not None), None)
            if done is None:
                time.sleep(.5)
                continue
            running.remove(done)
            free.append(int(done.args[2]))
            if done.returncode:
                raise SystemExit(f"a run failed: {done.args}")
            out.write(done.stdout.read())
            out.flush()


def table(path):
    arms = {}
    for line in open(path):
        r = json.loads(line)
        arms.setdefault(r["arm"], {})[r["seed"]] = r
    def show(by, k): return f"{statistics.mean(r[k] for r in by.values()):.1f} ({min(r[k] for r in by.values()):.0f} to {max(r[k] for r in by.values()):.0f})"
    print("| Taught with | Runs | Programs it trained on | New programs, known families | New programs, new family |\n|---|---:|---:|---:|---:|")
    for arm in ARMS | LONG:
        if arm in arms:
            print(f"| {arm} | {len(arms[arm])} | " + " | ".join(show(arms[arm], k) for k in ("trained", "unseen", "new")) + " |")
    print("\n| Comparison | New programs, known families | New programs, new family |\n|---|---|---|")
    for a, b in (("512 programs", "8 programs"), ("512 programs", "64 programs"), ("512 programs", "512, copy"), ("512 programs", "512, win"),
                 ("512 programs, 4x", "512 programs"), ("512, copy, 4x", "512, copy"), ("512 programs, 4x", "512, copy, 4x")):
        if not (a in arms and b in arms):
            continue
        cells = []
        for k in ("unseen", "new"):
            d = [arms[a][s][k] - arms[b][s][k] for s in arms[a] if s in arms.get(b, {})]
            half = 2.365 * statistics.stdev(d) / math.sqrt(len(d))  # eight seeds
            cells.append(f"{statistics.mean(d):+.1f} ({statistics.mean(d) - half:+.1f} to {statistics.mean(d) + half:+.1f})")
        print(f"| {a} against {b} | " + " | ".join(cells) + " |")
    for arm in ("512 programs", "512 programs, 4x"):
        if arm in arms:
            d = [statistics.mean(r["adapt"]["from many"]) - statistics.mean(r["adapt"]["from scratch"]) for r in arms[arm].values()]
            half = 2.365 * statistics.stdev(d) / math.sqrt(len(d))
            print(f"\n{arm}, updates to learn one new program against a beginner: {statistics.mean(d):+.1f} ({statistics.mean(d) - half:+.1f} to {statistics.mean(d) + half:+.1f})")
    print("\n| New family | Untrained | After many programs | Updates to learn one new program, from many | from scratch |\n|---|---:|---:|---:|---:|")
    for f in FAMILIES:
        by = [r for r in arms["512 programs"].values() if r["held_out"] == f]
        if by:
            print(f"| {f} | {statistics.mean(r['untrained'] for r in by):.0f} | {statistics.mean(r['new'] for r in by):.0f} | " + " | ".join(f"{statistics.mean(statistics.mean(r['adapt'][k]) for r in by):.0f}" for k in ("from many", "from scratch")) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "--make":
        make(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), *sys.argv[6:7])
    elif sys.argv[1] == "--study":
        study(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "--untaught":
        untaught(sys.argv[2])
    elif sys.argv[1] == "--table":
        table(sys.argv[2])
    else:
        print(json.dumps(run(sys.argv[1], sys.argv[2], int(sys.argv[3]), *map(float, sys.argv[4:5]))))
