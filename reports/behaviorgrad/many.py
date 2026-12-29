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
    """For many programs [program, state, option]: the chance to win from the first state when every turn takes one of the picked options at random"""
    import numpy as np
    programs, states, options = pick.shape
    odds = pick / np.maximum(pick.sum(2, keepdims=True), 1)
    over = won | ~pick.any(2)
    odds, line = np.where(over[..., None], 0, odds), (to + np.arange(programs)[:, None, None] * states).reshape(-1)
    at = np.zeros((programs, states))
    at[:, 0] = 1
    for turn in range(int(limit.max())):
        new = at * over + np.bincount(line, (at[..., None] * odds).reshape(-1), programs * states).reshape(programs, states)
        at = np.where((turn < limit)[:, None], new, at)
    assert (abs(at.sum(1) - 1) < 1e-6).all()
    return (at * won).sum(1)


def habits(options, open_):
    """Two ways to play without any thought: any allowed option, and whatever gets closest to the goal right away"""
    import numpy as np
    may = open_ & (options[..., 0] > 0)
    after = np.where(may, options[..., 2], np.inf)
    return may, may & (after <= after.min(-1, keepdims=True))


def make(family, path, amount, seed, other=None, source=None, turns=False, tries=2048):
    """Programs that need at least 4 moves and are rarely won without thought, each a different one, solved and read by the language.
    source(chance) -> (program, without): without each of these moves the program has to be harder or impossible to win."""
    import numpy as np
    from behaviorgrad import bulk
    from behaviorgrad.reading import Reader
    r, tried, began = random.Random(f"{family} {seed}"), 0, time.time()
    seen, out, names, count = {str(n) for n in np.load(other)["names"]} if other else set(), {}, [], 0
    while len(names) < amount:
        made = [source(r) if source else (globals()[family](r), []) for _ in range(tries)]
        tried += tries
        rules = [bulk.Rules(p) for p, _ in made]
        fit = [i for i, x in enumerate(rules) if len(x.moves) <= OPTIONS]
        rules, without = [rules[i] for i in fit], [made[i][1] for i in fit]
        s = bulk.solve(rules, STATES, wanted=lambda far, _: (far >= 4) & np.isfinite(far))
        limit, moves = 2 * s.far[:, 0], np.array([len(x.moves) for x in s.rules])
        open_ = np.arange(s.next.shape[2]) < moves[:, None, None]
        luck = chance(np.broadcast_to(open_, s.next.shape), s.next, s.won, limit)
        name = [str((int(n), int(far[0]), sorted(Counter(int(f) if f < math.inf else math.inf for f in far[:n].tolist()).items()), sorted(at[0, :len(x.names)].tolist()), round(float(l), 9)))
                for n, far, at, x, l in zip(s.count, s.far, s.state, s.rules, luck)]
        good = np.flatnonzero(luck <= .2)
        needed = {i: [without[s.kept[i]][k] for k in range(len(without[s.kept[i]]))] for i in good}
        harder = {i: True for i in good}
        for k in range(max(map(len, needed.values()), default=0)):
            some = [i for i in good if len(needed[i]) > k]
            less = bulk.solve([s.rules[i] for i in some], STATES, [needed[i][k] for i in some]).without
            for i, far in zip(some, less):
                harder[i] &= bool(far > s.far[i, 0])
        q, o, p = (x.astype(np.float16) for x in bulk.read(s))
        easy = np.max([chance(pick, s.next, s.won, limit) for pick in habits(o, open_)], 0) > .2
        for i in good:
            if name[i] in seen or len(names) == amount:  # the same program under other names counts once
                continue
            seen.add(name[i])
            if not harder[i] or easy[i]:
                continue
            names.append(name[i])
            n, m, f = s.count[i], moves[i], len(s.rules[i].names)
            won, far, nxt = s.won[i, :n], s.far[i, :n], s.next[i, :n, :m]
            one = np.zeros(n)  # on the way of the one perfect game
            after = np.full((n, OPTIONS), np.inf)
            after[:, :m] = np.where(won[:, None], 0, 1 + far[nxt])
            to = np.tile(np.arange(n)[:, None], (1, OPTIONS))
            to[:, :m] = nxt
            at = 0
            while not won[at]:
                one[at], at = 1, nxt[at, int(after[at].argmin())]
            row = dict(quantities=_wide(q[i, :n], (FIELDS,)), options=_wide(o[i, :n], (OPTIONS,)), pairs=_wide(p[i, :n], (OPTIONS, FIELDS)), next=to + count, after=after,
                       open=np.broadcast_to(np.arange(OPTIONS) < m, (n, OPTIONS)), won=won, far=far, one=one, first=[count])
            if turns:
                read, row["turns"] = Reader(s.rules[i].task), np.zeros((n, OPTIONS, FIELDS, FIELDS, 2))
                row["turns"][~won, :m, :f, :f] = [read.turns(read.task.start(**dict(zip(s.rules[i].names, x)))) for x, w in zip(s.state[i, :n, :f].tolist(), won) if not w]
            for k, v in row.items():
                out.setdefault(k, []).append(v)
            count += n
    data = {k: np.concatenate(v) for k, v in out.items()}
    far = data["far"][data["first"]]
    np.savez(path, names=np.array(names), **{k: v.astype(np.float16 if v.dtype.kind == "f" else v.dtype) for k, v in data.items()})
    print(f"{family}: {amount} programs from {tried} tries, {count} states, {statistics.median(far):.0f} moves in the middle and {max(far):.0f} at most, {time.time() - began:.0f} s", flush=True)


def _wide(x, shape):
    """Cut or filled up with nothing after the first axis"""
    import numpy as np
    out = np.zeros((len(x), *shape, x.shape[-1]), x.dtype)
    cut = tuple(slice(min(a, b)) for a, b in zip(x.shape[1:], shape))
    out[(slice(None), *cut)] = x[(slice(None), *cut)]
    return out


# The student

def _tell():
    """The messages between options and quantities: relu(pair + quantity + option), the first half summed for each option and the second for each quantity.
    A GPU spends most of its time on moving numbers here. So nothing is stored for the pairs, each sum works them out again. The barriers keep the compiler from undoing that."""
    import jax
    import jax.numpy as jnp
    apart = jax.lax.optimization_barrier

    def total(e, q, o, both):
        def half(side, axis):
            e_, q_, o_ = apart((e, q, o))
            return jnp.where(both, jnp.maximum(e_[..., side] + q_[:, None, :, side] + o_[:, :, None, side], 0), 0).sum(axis)
        return half(slice(None, WIDTH), 2), half(slice(WIDTH, None), 1)
    tell = jax.custom_vjp(total)

    def back(kept, g):
        def pulled():
            (e, q, o), (to_o, to_q) = apart((kept[:3], g))
            shape = *e.shape[:3], WIDTH
            asked = jnp.concatenate([jnp.broadcast_to(to_o[:, :, None], shape), jnp.broadcast_to(to_q[:, None], shape)], -1)
            return jnp.where((e + q[:, None] + o[:, :, None] > 0) & kept[3], asked, 0)
        return pulled(), pulled().sum(1), pulled().sum(2), None
    tell.defvjp(lambda *x: (total(*x), x), back)
    return tell


def network(turns=False, half=False):
    """Quantities and options tell each other about themselves, over and over with the same weights. Any number of either fits, in any order.
    turns: it also reads how the result of an option turns with each quantity, and hears from those quantities along it.
    half: the messages take half the room (bfloat16). What is learnt, the averages and the scores keep full precision."""
    import jax
    import jax.numpy as jnp
    from behaviorgrad.reading import OPTION, PAIR, QUANTITY

    def dense(key, a, c, scale=1.): return jax.random.normal(key, (a, c)) * scale / math.sqrt(a), jnp.zeros(c)
    low, full, tell = jnp.bfloat16 if half else jnp.float32, jnp.float32, _tell()
    def put(p, x): return x.astype(low) @ p[0].astype(low) + p[1].astype(low)
    def last(p, x): return x @ p[0] + p[1]
    def level(x):
        x = x.astype(full)
        return (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)  # also for rows that are empty

    def init(key):
        k, w = jax.random.split(key, 10), WIDTH
        return dict(q=dense(k[0], QUANTITY, w), o=dense(k[1], OPTION, w), p=dense(k[2], PAIR, 2 * w), fq=dense(k[3], w, 2 * w, .6), fo=dense(k[4], w, 2 * w, .6),
                    qa=dense(k[5], 2 * w, 2 * w), qb=dense(k[6], 2 * w, w, .5), oa=dense(k[7], 2 * w, 2 * w), ob=dense(k[8], 2 * w, w, .5),
                    score=dense(k[9], w, 1, .01), value=dense(k[9], w, 1, .01)) | (dict(own=dense(k[2], 4, 2 * w), up=dense(k[3], w, 2 * w, .6), down=dense(k[4], w, 2 * w, .6)) if turns else {})

    def apply(p, x):
        """x: a batch of moments. Returns a score for every option, and one number for the moment"""
        there, open_ = (x["quantities"][..., -1:] != 0) | (jnp.abs(x["pairs"]).sum((1, 3))[..., None] > 0) | (x["quantities"][..., 4:5] > 0), x["open"][..., None]
        q, o, e = put(p["q"], x["quantities"]) * there, put(p["o"], x["options"]) * open_, put(p["p"], x["pairs"])
        both = there[:, None] & open_[:, :, None]
        if turns:  # [moment, option, quantity, other, up or down]
            own = jnp.diagonal(x["turns"], axis1=2, axis2=3).swapaxes(2, 3)
            e = e + put(p["own"], jnp.concatenate([own, x["turns"].sum(3) - own], -1))
        for _ in range(ROUNDS):
            heard = sum(jnp.einsum("boji,biw->bojw", x["turns"][..., c].astype(low), put(p[k], level(q)) * there) for c, k in enumerate(("up", "down"))) if turns else 0
            to_o, to_q = tell(e + heard, put(p["fq"], level(q)), put(p["fo"], level(o)), both)
            o = o + put(p["ob"], jax.nn.relu(put(p["oa"], jnp.concatenate([level(o).astype(low), to_o], -1))))
            q = q + put(p["qb"], jax.nn.relu(put(p["qa"], jnp.concatenate([level(q).astype(low), to_q], -1))))
        return jnp.where(x["open"], last(p["score"], level(o))[..., 0], -1e9), last(p["value"], (level(o) * open_).sum(1) / open_.sum(1))[..., 0]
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
