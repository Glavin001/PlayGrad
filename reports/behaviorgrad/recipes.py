"""Do derived signals teach something general? Random recipe books of 2 to 4 things for training, unseen books and longer ones for the test.
The protocol is in docs/research/behaviorgrad.md. Run from the repository root:

    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/recipes.py all 0          # one arm, one seed
    JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/recipes.py --study OUT.jsonl
    python reports/behaviorgrad/recipes.py --table OUT.jsonl [ARM TO COMPARE WITH]
"""
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import zlib

BUDGET, GAMES, HORIZON, MOST = {"reward": 300_000, "copy": 10_000, "judge": 10_000}, {"reward": 64, "copy": 16, "judge": 16}, 40, 5000
SIGNALS = "best", "regret", "allowed", "steps"
ARMS = {  # how it learns, and from what
    "win": ("reward", ()), "progress": ("reward", ("progress",)), "derived reward": ("reward", ("derived",)),
    "copy": ("copy", ("best",)), "copy, solving free": ("copy", ("best", "free")), "best only": ("judge", ("best",)), "any win in time": ("judge", ("time",)), "all": ("judge", SIGNALS),
    **{f"all but {s}": ("judge", tuple(x for x in SIGNALS if x != s)) for s in SIGNALS}}
KEPT = "best", "regret", "allowed"  # second round: "steps" cost least to leave out, so it went first
SECOND = {f"all but steps, {s}": ("judge", tuple(x for x in KEPT if x != s)) for s in KEPT}
ARMS |= SECOND
RATES = {  # tuned on seeds 100 to 103
    "win": 3e-4, "progress": 3e-4, "derived reward": 1e-3, "copy": .01, "copy, solving free": 3e-3, "any win in time": 3e-3, "best only": .01, "all": 3e-3,
    "all but best": .01, "all but regret": 3e-3, "all but allowed": 3e-3, "all but steps": .01}


def held_out(s):
    """A fifth of all recipe books never appears in training, whatever its amounts."""
    return zlib.crc32(repr((s.length, s.first, s.second, s.gives)).encode()) % 5 == 0


def book(t, rng, lengths, test):
    while True:
        s = t.start(rng, length=rng.randint(*lengths))
        if held_out(s) == test:
            return s


def panels(t, n=200, seed=12345):
    """Unseen books of familiar length, and longer ones. Only books in which a game can be lost. (start, fewest moves)"""
    import behaviorgrad as bg
    kept = Path("runs/behaviorgrad-panels.json")  # solving the long books takes most of a minute
    if kept.exists():
        return {k: [(t.start(**s), f) for s, f in v] for k, v in json.loads(kept.read_text()).items()}
    rng, out = random.Random(seed), {}
    for name, lengths in (("unseen", (2, 4)), ("longer", (5, 6))):
        out[name] = []
        while len(out[name]) < n:
            s = book(t, rng, lengths, True)
            try:
                sol = bg.solve(t, [s], 20_000)
            except bg.TooLarge:
                continue
            if math.inf in sol.far:
                out[name].append((s, sol.far[0]))
    kept.parent.mkdir(exist_ok=True)
    kept.write_text(json.dumps({k: [(s.dict(), f) for s, f in v] for k, v in out.items()}))
    return out


def student(b, key, width=48):
    """Reads the book from its last thing to its first and back, with the same weights for every thing, so any length fits."""
    import jax
    import jax.numpy as jnp
    n = b.task.fields["first"].n

    def look(row):
        have = row["have"].astype(jnp.float32)
        i = jnp.arange(n)
        on = (i < row["length"]).astype(jnp.float32)
        last = (i == row["length"] - 1).astype(jnp.float32)
        def numbers(x): return jnp.stack([jnp.log1p(x), jnp.minimum(x, 4) / 4], -1)
        def small(x): return jax.nn.one_hot(x, 3)
        before = jnp.concatenate([jnp.zeros(1), have[:n - 1]])
        x = jnp.concatenate([numbers(have[:n]), numbers(before), numbers(have[1:]), small(row["first"]), small(row["second"]), small(row["gives"]),
                             last[:, None], last[:, None] * row["wanted"] / 3], -1)
        return x, on

    def dense(key, a, c, scale=1.): return jax.random.normal(key, (a, c)) * scale / math.sqrt(a), jnp.zeros(c)
    def put(p, x): return x @ p[0] + p[1]
    wide = look(jax.tree.map(lambda v: v[0], b.pack([b.task.start()])))[0].shape[-1]
    k = jax.random.split(key, 12)
    params = dict(read=dense(k[0], wide, width), mix=dense(k[1], 2 * width, width),
                  **{f"{d}{g}": dense(k[i], 2 * width, width) for i, (d, g) in enumerate(((d, g) for d in "ab" for g in "zrh"), 2)},
                  score=dense(k[8], width, 1, .01), allowed=dense(k[9], width, 1, .01), steps=dense(k[10], width, 1, .01))

    def turn(p, d, h, x):
        z, r = jax.nn.sigmoid(put(p[d + "z"], jnp.concatenate([h, x]))), jax.nn.sigmoid(put(p[d + "r"], jnp.concatenate([h, x])))
        return (1 - z) * h + z * jnp.tanh(put(p[d + "h"], jnp.concatenate([r * h, x])))

    def apply(p, row):
        x, on = look(row)
        x = jnp.tanh(put(p["read"], x))
        def pass_(d, xs, on, back):
            def go(h, xo): new = jnp.where(xo[1] > 0, turn(p, d, h, xo[0]), h); return new, new
            return jax.lax.scan(go, jnp.zeros(width), (xs, on), reverse=back)[1]
        up = pass_("a", x, on, True)
        down = pass_("b", up, on, False)
        h = jnp.tanh(put(p["mix"], jnp.concatenate([up, down], -1)))
        mean = (h * on[:, None]).sum(0) / on.sum()
        return dict(scores=put(p["score"], h)[:, 0], allowed=put(p["allowed"], h)[:, 0], steps=put(p["steps"], mean)[0])
    return params, jax.vmap(apply, (None, 0))


def run(arm, seed, budget=None, rate=None, test=None, every=200, stop=None):
    """every: updates between two tests of a reward arm. stop(history): ends the run early"""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    import behaviorgrad as bg
    from behaviorgrad.learn import best_loss, regret_loss
    from behaviorgrad.programs.recipes import Book
    from behaviorgrad.solve import GAMMA

    how, signals = ARMS[arm]
    budget, games = budget or BUDGET[how], GAMES[how]
    t, b, rng, key, began = bg.task(Book), bg.Batch(Book), random.Random(seed), jax.random.key(seed), time.time()
    key, k = jax.random.split(key)
    params, apply = student(b, k)
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(rate or RATES[arm]))
    held, spent, updates, solved, played = opt.init(params), 0, 0, 0, 0
    test = test or panels(t)

    @jax.jit
    def play(params, s, key):
        def go(s, key):
            out = apply(params, s)
            move = jax.random.categorical(key, out["scores"])
            return b.step(s, move, None), (s, move, jax.nn.log_softmax(out["scores"])[jnp.arange(len(move)), move], out["steps"])
        return jax.lax.scan(go, s, jax.random.split(key, HORIZON))

    @jax.jit
    def wins(params, s, limit):
        def go(s, _):
            s = b.step(s, apply(params, s)["scores"].argmax(1), None)
            return s, s["stage"] == b.win
        won = jax.lax.scan(go, s, None, 120)[1]
        return (won & (jnp.arange(1, 121)[:, None] <= limit)).any(0).mean()
    sets = {n: (b.pack([s for s, _ in p]), jnp.array([math.ceil(1.2 * f) for _, f in p])) for n, p in test.items()}
    def score(): return {n: round(100 * float(wins(params, *v)), 1) for n, v in sets.items()}
    history = [(0, 0, score())]

    if how == "reward":
        def loss(params, s, move, old, gain, goal, live):
            out = apply(params, s)
            logp = jax.nn.log_softmax(out["scores"])
            ratio = jnp.exp(logp[jnp.arange(len(move)), move] - old)
            policy = -jnp.minimum(ratio * gain, jnp.clip(ratio, .8, 1.2) * gain)
            spread = -(jnp.exp(logp) * logp).sum(1)
            return ((policy + .5 * (out["steps"] - goal) ** 2 - .01 * spread) * live).sum() / live.sum()

        @jax.jit
        def update(params, held, data, order):
            def go(c, i):
                step, held = opt.update(jax.grad(loss)(c[0], *jax.tree.map(lambda v: v[i], data)), c[1])
                return (optax.apply_updates(c[0], step), held), None
            return jax.lax.scan(go, (params, held), order)[0]
        value_of = jax.jit(lambda params, s: apply(params, s)["steps"])

        def potential(rows, judge):
            if not signals:
                return 0.
            if signals == ("derived",):
                flat = {k: np.asarray(v).reshape(-1, *v.shape[2:]) for k, v in rows.items()}
                raw = np.concatenate([v.reshape(len(v), -1) for v in flat.values()], 1)
                _, first, back = np.unique(raw, axis=0, return_index=True, return_inverse=True)
                states = b.unpack({k: v[first] for k, v in flat.items()})
                far = np.array([min([j.far[j.index[s.key()]] for j in judge if s.key() in j.index], default=math.inf) for s in states])
                top = max(max((f for f in j.far if f < math.inf), default=0) for j in judge) + 1
                return np.where(np.isfinite(far), 1 - far / top, 0.)[back.reshape(-1)].reshape(rows["stage"].shape)
            made = np.asarray(rows["have"])[..., 1:] > 0  # written by hand: the furthest thing in stock
            return np.where(np.asarray(rows["stage"]) == b.win, 1., (made * np.arange(1, made.shape[-1] + 1)).max(-1) / np.asarray(rows["length"]) * .9)

        while spent < budget and not (stop and stop(history)):
            starts, judge = [book(t, rng, (2, 4), False) for _ in range(games)], []
            if signals == ("derived",):
                for s in starts:
                    try:
                        judge.append(bg.solve(t, [s], MOST))
                        spent += judge[-1].cost
                    except bg.TooLarge:
                        spent += MOST * len(t.moves)
                if not judge:
                    continue
            key, k = jax.random.split(key)
            end, (s, move, old, value) = play(params, b.pack(starts), k)
            after = {k: jnp.concatenate([v[1:], end[k][None]]) for k, v in s.items()}
            live = np.asarray(s["stage"]) < b.win
            spent += int(live.sum())
            played += int(live.sum())
            paid = (np.asarray(after["stage"]) == b.win) * live * 1. + (GAMMA * potential(after, judge) - potential(s, judge)) * live
            value = np.asarray(value) * live
            nxt = np.concatenate([value[1:], np.asarray(value_of(params, end))[None] * (np.asarray(end["stage"]) < b.win)])
            gain, run_ = np.zeros_like(value), 0.
            for i in reversed(range(HORIZON)):
                run_ = (paid[i] + GAMMA * nxt[i] - value[i] + GAMMA * .95 * run_) * live[i]
                gain[i] = run_
            goal = gain + value
            gain = (gain - gain[live].mean()) / (gain[live].std() + 1e-6)
            flat = lambda v: jnp.asarray(v).reshape(-1, *v.shape[2:])
            data = [{k: flat(v) for k, v in s.items()}, flat(move), flat(old), flat(gain), flat(goal), flat(live * 1.)]
            draw = np.random.default_rng(rng.getrandbits(32))
            order = np.concatenate([draw.permutation(games * HORIZON).reshape(-1, 256) for _ in range(4)])
            params, held = update(params, held, data, order)
            updates += len(order)
            if updates % every < len(order):
                history.append((spent, played, score()))
    else:
        def loss(params, rows, steps, allowed, left):
            out = apply(params, rows)
            each = dict(time=lambda: best_loss(out["scores"], jnp.where(steps <= left[:, None], 1., 2.)),  # zero exactly when the game is still won in time
                        best=lambda: best_loss(out["scores"], steps), regret=lambda: regret_loss(out["scores"], steps),
                        allowed=lambda: optax.sigmoid_binary_cross_entropy(out["allowed"], allowed).mean(1),
                        steps=lambda: optax.huber_loss(out["steps"], jnp.log1p(steps.min(1))))
            total = sum(each[k]() for k in signals if k in each)
            return total.mean(), total

        @jax.jit
        def update(params, held, rows, steps, allowed, left):
            grad, each = jax.grad(loss, has_aux=True)(params, rows, steps, allowed, left)
            step, held = opt.update(grad, held)
            return optax.apply_updates(params, step), held, each
        rows, told, open_, lefts, weight = [], [], [], np.zeros(0, np.float32), np.zeros(0)
        while spent < budget and not (stop and stop(history)):
            starts, sols = [], []
            while len(starts) < games:
                s = book(t, rng, (2, 4), False)
                try:
                    sols.append(bg.solve(t, [s], MOST))
                    spent += len(sols[-1].way(s)) if "free" in signals else sols[-1].cost
                    starts.append(s)
                except bg.TooLarge:
                    spent += 0 if "free" in signals else MOST * len(t.moves)
            solved += games
            met = {}
            if how == "copy":  # states and moves of one perfect game per book
                for s, sol in zip(starts, sols):
                    for m in sol.way(s):
                        i, j = sol.index[s.key()], t.moves.index(m)
                        met[s.key()] = (s, [0. if a == j else math.inf for a in range(len(t.moves))], sol.open[i], 0)
                        s = t.step(s, m)
            else:  # states the student gets into, every option judged
                key, k = jax.random.split(key)
                _, (seen, *_) = play(params, b.pack(starts), k)
                for g, sol in enumerate(sols):
                    game = {k: np.asarray(v[:, g]) for k, v in seen.items()}
                    clock = math.ceil(1.2 * sol.far[0])
                    for at, s in enumerate(b.unpack(game)):
                        k = (s.key(), at) if signals == ("time",) else s.key()
                        if s.stage == "play" and k not in met:
                            spent += 1
                            i = sol.index[s.key()]
                            if sol.far[i] < math.inf and (signals != ("time",) or sol.far[i] <= clock - at):
                                met[k] = (s, [sol._after(to) for to in sol.next[i]], sol.open[i], clock - at)
            new = b.pack([v[0] for v in met.values()])
            rows = {k: np.concatenate([rows[k], v]) for k, v in new.items()} if len(told) else {k: np.asarray(v) for k, v in new.items()}
            told = np.concatenate([told, [v[1] for v in met.values()]]) if len(told) else np.array([v[1] for v in met.values()], np.float32)
            open_ = np.concatenate([open_, [v[2] for v in met.values()]]) if len(open_) else np.array([v[2] for v in met.values()], np.float32)
            lefts = np.concatenate([lefts, np.array([v[3] for v in met.values()], np.float32)])
            weight = np.concatenate([weight, np.full(len(met), 5.)])
            draw = np.random.default_rng(rng.getrandbits(32))
            for _ in range(60):
                p = weight + .1 * weight.mean() + 1e-6
                i = draw.choice(len(p), 256, p=p / p.sum())
                params, held, each = update(params, held, {k: v[i] for k, v in rows.items()}, told[i].astype(np.float32), open_[i].astype(np.float32), lefts[i])
                weight[i] = np.asarray(each)
                updates += 1
            history.append((spent, spent, score()))
    final = score()
    return dict(arm=arm, seed=seed, rate=rate or RATES[arm], **final, mean=round(sum(final.values()) / 2, 1), spent=spent, updates=updates, books=solved,
                seconds=round(time.time() - began), history=history)


T95 = {4: 3.182, 5: 2.776, 48: 2.012}


def table(path, base="all"):
    rows = [json.loads(line) for line in open(path)]
    arms = {}
    for r in rows:
        arms.setdefault(r["arm"], {})[r["seed"]] = r
    print(f"| Learns from | Runs | Moves spent | Unseen books | Longer books | Mean | Against {base} (95% interval) |\n|---|---:|---:|---:|---:|---:|---|")
    for arm, by in sorted(arms.items(), key=lambda x: -statistics.mean(r["mean"] for r in x[1].values())):
        cells = [str(len(by)), f"{statistics.mean(r['spent'] for r in by.values()):,.0f}"] + [f"{statistics.mean(r[k] for r in by.values()):.1f}" for k in ("unseen", "longer", "mean")]
        gap = [r["mean"] - arms[base][s]["mean"] for s, r in by.items() if s in arms.get(base, {})]
        if arm != base and len(gap) > 1:
            half = T95[len(gap)] * statistics.stdev(gap) / math.sqrt(len(gap))
            cells.append(f"{statistics.mean(gap):+.1f} ({statistics.mean(gap) - half:+.1f} to {statistics.mean(gap) + half:+.1f})")
        else:
            cells.append("")
        print(f"| {arm} | {' | '.join(cells)} |")
    print("\nRewards along the way. Mean of both panels at the first test after that many moves:\n\n| Learns from | Counting | 20,000 | 50,000 | 100,000 | 200,000 | 300,000 |\n|---|---|---:|---:|---:|---:|---:|")
    for arm, by in arms.items():
        if ARMS.get(arm, ("",))[0] == "reward":
            for col, word in ((0, "all moves"), (1, "only moves played")):
                if col and arm != "derived reward":
                    continue
                cells = []
                for most in (20_000, 50_000, 100_000, 200_000, 300_000):
                    at = [next((sum(h[2].values()) / 2 for h in r["history"] if h[col] >= most), None) for r in by.values()]
                    cells.append(f"{statistics.mean(at):.1f}" if None not in at else "")
                print(f"| {arm} | {word} | {' | '.join(cells)} |")


def study(path, arms=()):
    jobs = [(a, s) for s in range(48) for a in arms or [a for a in ARMS if a not in SECOND] if s < (5 if ARMS[a][0] == "reward" else 48)]
    running = []
    with open(path, "a") as out:
        while jobs or running:
            while jobs and len(running) < 4:
                a, s = jobs.pop(0)
                running.append(subprocess.Popen([sys.executable, __file__, a, str(s)], stdout=subprocess.PIPE, text=True))
            done = next((p for p in running if p.poll() is not None), None)
            if done is None:
                time.sleep(.5)
                continue
            running.remove(done)
            line = done.stdout.read()
            if done.returncode:
                raise SystemExit(f"a run failed: {done.args}")
            out.write(line)
            out.flush()


if __name__ == "__main__":
    if sys.argv[1] == "--study":
        study(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "--table":
        table(*sys.argv[2:4])
    else:
        print(json.dumps(run(sys.argv[1], int(sys.argv[2]), *([int(sys.argv[3])] if len(sys.argv) > 3 else []), *([float(sys.argv[4])] if len(sys.argv) > 4 else []))))
