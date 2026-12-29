"""Does the gradient of winning teach better than rewards, and than best moves? The protocol and the results are in docs/research/gradient.md.
Run from the repository root:

    export JAX_PLATFORMS=cpu PYTHONPATH=.
    python reports/behaviorgrad/gradients.py run Doors gradient 10            # one run: world, student, seed
    python reports/behaviorgrad/gradients.py tune OUT.jsonl World ...         # seeds 100 to 102, every setting
    python reports/behaviorgrad/gradients.py study OUT.jsonl TUNED.jsonl World ...   # seeds 10 to 19, the best setting of each student
    python reports/behaviorgrad/gradients.py table OUT.jsonl
    python reports/behaviorgrad/gradients.py blocks OUT.jsonl                 # test 3: does the gradient of every building block teach?
    python reports/behaviorgrad/gradients.py blocks-table OUT.jsonl
"""
import json
import math
import random
import statistics
import subprocess
import sys
import time

BUDGET = 1_000_000  # simulated moves in one run
TESTS, ENOUGH = 1000, .95
STUDENTS = "PPO", "best moves", "gradient", "plain gradient"
RATES = .001, .003, .01
SETTINGS = {"PPO": [dict(rate=r, games=g) for r in RATES for g in (8, 64)], **{s: [dict(rate=r) for r in RATES] for s in STUDENTS[1:]}}
TUNE, SEEDS = range(100, 103), range(10, 20)


def find(name):
    from behaviorgrad.programs.delivery import Deliver
    from behaviorgrad.programs.doors import Doors
    from behaviorgrad.programs.workshop import MakeTool
    return {p.__name__: p for p in (Deliver, Doors, MakeTool)}[name]


def tester(program, student, options, limit):
    """Share of 1,000 games won with the student's best move. The same first states and the same luck for everybody."""
    import jax
    import behaviorgrad as bg
    from behaviorgrad.batch import batch
    from behaviorgrad.learn import _player
    t, b, rng = bg.task(program), batch(program), random.Random(12345)
    run, rows, key = _player(b, student, options, limit), b.pack([t.start(rng) for _ in range(TESTS)]), jax.random.key(12345)
    won = jax.jit(lambda params: (run(params, rows, key, True)[0]["stage"] == b.win).mean())
    return lambda params: float(won(params))


class Watch:
    """Tests a student along the way. It is done when it wins 95% of the games in two tests in a row."""
    def __init__(self, test, moves=BUDGET, updates=20_000):
        self.test, self.most, self.updates, self.history, self.began, self.testing = test, moves, updates, [], time.time(), 0.
        self.done = None

    def __call__(self, params, cost):
        at = time.time()
        wins = self.test(params)
        self.testing += time.time() - at
        spent = dict(moves=int(cost["moves simulated"]), updates=int(cost["updates"]), seconds=round(time.time() - self.began - self.testing, 2))
        if self.done is None and self.history and min(wins, self.history[-1][1]) >= ENOUGH:
            self.done = spent
        self.history.append((spent["moves"], wins, spent["updates"]))
        self.spent = spent
        return self.done is not None or spent["moves"] >= self.most or spent["updates"] >= self.updates


class Reader:
    """The student of recipes.py, which reads a book of any length, as a student for bg.teach. It gets the numbers of batch.see and turns them back into the book."""
    def __init__(self):
        import jax
        from recipes import student
        from behaviorgrad.batch import batch
        from behaviorgrad.programs.recipes import Book
        self.b = batch(Book)
        self.new = lambda key: student(self.b, key)[0]
        self.read = student(self.b, jax.random.key(0))[1]

    def rows(self, seen):
        import jax.numpy as jnp
        out, at = {}, 0
        for k, kind in self.b.task.fields.items():
            n, one = getattr(kind, "n", 1), getattr(kind, "kind", kind)
            x, at = seen[..., at:at + n], at + n
            x = jnp.sign(x) * jnp.expm1(jnp.abs(x)) if one.high is None else one.low + (x + 1) * (one.high - one.low) / 2
            out[k] = jnp.round(x).astype(jnp.int32) if hasattr(kind, "n") else jnp.round(x[..., 0]).astype(jnp.int32)
        return out

    def init(self, key, seen): return self.new(key)
    def apply(self, params, seen): return self.read(params, self.rows(seen))["scores"]


def books_test():
    """Share of 200 unseen and 200 longer books won within 1.2 times the fewest moves, as in recipes.py"""
    import jax
    import jax.numpy as jnp
    import behaviorgrad as bg
    from recipes import panels
    from behaviorgrad.programs.recipes import Book
    student, b = Reader(), bg.Batch(Book)
    sets = {n: (b.pack([s for s, _ in p]), jnp.array([math.ceil(1.2 * f) for _, f in p])) for n, p in panels(bg.task(Book)).items()}

    @jax.jit
    def wins(params, s, limit):
        def go(s, _):
            s = b.step(s, student.read(params, s)["scores"].argmax(1), None)
            return s, s["stage"] == b.win
        won = jax.lax.scan(go, s, None, 120)[1]
        return (won & (jnp.arange(1, 121)[:, None] <= limit)).any(0).mean()
    return lambda params: {n: float(wins(params, *v)) for n, v in sets.items()}


def books_pool(seed):
    """Books of 2 to 4 things for training, without the fifth of all books that is kept for the test"""
    import behaviorgrad as bg
    from recipes import MOST, book
    from behaviorgrad.gradient import Pool
    from behaviorgrad.programs.recipes import Book
    t = bg.task(Book)
    return Pool(Book, lambda rng: book(t, rng, (2, 4), False), MOST)


def ppo(program, seed, watch, student, options, limit, rate, games):
    """Learns from the games it plays and a reward of 1 for winning. PPO as it is commonly set: 4 passes over every batch, clip 0.2, lambda 0.95, entropy 0.01."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    import behaviorgrad as bg
    from behaviorgrad.batch import batch
    from behaviorgrad.learn import Net
    from behaviorgrad.solve import GAMMA
    t, b, rng, key, critic = bg.task(program), batch(program), random.Random(seed), jax.random.key(seed), Net(1)
    seen = b.see(b.pack([t.start(rng)]))
    params = student.init(key, seen), critic.init(jax.random.fold_in(key, 1), seen)
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(rate))
    held, cost = opt.init(params), {"moves simulated": 0, "updates": 0}

    def value(params, seen): return critic.apply(params[1], seen)[..., 0]

    @jax.jit
    def play(params, s, key):
        def move(s, key):
            a, c = jax.random.split(key)
            seen = b.see(s)
            odds = jax.nn.log_softmax(student.apply(params[0], seen))
            pick = jax.random.categorical(a, odds)
            new, paid = b.step_and_cost(s, options[pick], jax.random.split(c, games))
            return new, dict(seen=seen, pick=pick, old=jnp.take_along_axis(odds, pick[:, None], 1)[:, 0], value=value(params, seen), paid=paid,
                             live=s["stage"] < b.win, won=(new["stage"] == b.win) & (s["stage"] != b.win), over=new["stage"] >= b.win)
        end, d = jax.lax.scan(move, s, jax.random.split(key, limit))

        def back(c, x):  # generalised advantage estimation
            after, gain = c
            fade = GAMMA ** x["paid"]
            gain = x["won"] * fade + fade * after * ~x["over"] - x["value"] + fade * .95 * gain * ~x["over"]
            return (x["value"], gain), gain
        _, d["gain"] = jax.lax.scan(back, (value(params, b.see(end)), jnp.zeros(games)), d, reverse=True)
        return d

    def loss(params, d):
        odds = jax.nn.log_softmax(student.apply(params[0], d["seen"]))
        ratio = jnp.exp(jnp.take_along_axis(odds, d["pick"][:, None], 1)[:, 0] - d["old"])
        gain = (d["gain"] - d["gain"].mean()) / (d["gain"].std() + 1e-8)
        return (-jnp.minimum(ratio * gain, jnp.clip(ratio, .8, 1.2) * gain) + .5 * (value(params, d["seen"]) - d["gain"] - d["value"]) ** 2 + .01 * (jnp.exp(odds) * odds).sum(1)).mean()

    @jax.jit
    def update(params, held, d):
        step, held = opt.update(jax.grad(loss)(params, d), held)
        return optax.apply_updates(params, step), held
    draw = np.random.default_rng(seed)
    while not watch(params[0], cost):
        key, k = jax.random.split(key)
        d = {k: np.asarray(v).reshape(-1, *v.shape[2:]) for k, v in play(params, b.pack([t.start(rng) for _ in range(games)]), k).items()}
        live = np.flatnonzero(d["live"])
        cost["moves simulated"] += len(live)
        size = 256 if len(live) >= 256 else 64
        for _ in range(4):
            order = draw.permutation(live) if len(live) >= size else draw.choice(live, size)
            for i in range(0, len(order) - size + 1, size):
                params, held = update(params, held, {k: v[order[i:i + size]] for k, v in d.items()})
                cost["updates"] += 1


def run(world, who, seed, setting):
    import jax.numpy as jnp
    import behaviorgrad as bg
    from behaviorgrad.learn import Net
    program = find(world)
    t = bg.task(program)
    options, limit = jnp.arange(len(t.moves)), t.limit or 100
    student = Net(len(options))
    watch = Watch(tester(program, student, options, limit))
    if who == "PPO":
        ppo(program, seed, watch, student, options, limit, **setting)
    else:
        how = dict(guide="relax") if who == "best moves" else dict(guide="gradient", losses=("sized" if who == "gradient" else "plain",))
        bg.teach(program, budget=10 ** 9, seed=seed, student=student, until=2., watch=watch, **how, **setting)
    wins = [w for _, w, _ in watch.history]
    return dict(world=world, student=who, seed=seed, setting=setting, done=watch.done, wins=wins[-1], best=max(wins), spent=watch.spent, history=watch.history[::max(1, len(wins) // 50)])


# Test 3: every building block on its own

FEW, RUNS = 50, 10  # runs of the program, and students


def block(name):
    """A small network learns one building block from 50 runs: from results, from results and gradients, and from as many results as numbers in the second"""
    from behaviorgrad.blocks import BLOCKS
    from behaviorgrad.calculation import compiled, teach
    f = BLOCKS[name].f
    wide = len(compiled(f).parts)
    out = dict(block=name, inputs=wide, errors={})
    for who, how, n in (("results", "true", FEW), ("gradient", "gradient", FEW), ("more results", "true", FEW * (1 + wide))):
        students = [teach(f, n, seed, guide=how, updates=1500) for seed in range(RUNS)]
        out["errors"][who] = [s.error / s.spread for s in students]
    return out


def teachable():
    """Blocks with an input that has a derivative which is not zero everywhere"""
    import numpy as np
    from behaviorgrad.blocks import BLOCKS
    from behaviorgrad.calculation import compiled
    for name, b in BLOCKS.items():
        r = compiled(b.f)
        _, slope, known, _ = r.all(r.draw(np.random.default_rng(0), 256))
        if (known & (slope != 0)).any():
            yield name


def blocks_table(path):
    rows = read(path)
    print("| Block | Inputs | 50 results | 50 results and gradients | Gradient better in | As many results as numbers |\n|---|---:|---:|---:|---:|---:|")
    for r in rows:
        a, b, c = (r["errors"][k] for k in ("results", "gradient", "more results"))
        print(f"| {r['block']} | {r['inputs']} | {statistics.mean(a):.3f} | {statistics.mean(b):.3f} | {sum(y < x for x, y in zip(a, b))} of {len(a)} | {statistics.mean(c):.3f} |")


# Many runs

def every(path, jobs, at_once=3, how="run"):
    """Runs all jobs in processes of their own and appends one line for each."""
    running = []
    with open(path, "a") as out:
        while jobs or running:
            while jobs and len(running) < at_once:
                running.append(subprocess.Popen([sys.executable, __file__, how, *map(str, jobs.pop(0))], stdout=subprocess.PIPE, text=True))
            done = next((p for p in running if p.poll() is not None), None)
            if done is None:
                time.sleep(.2)
                continue
            running.remove(done)
            line = done.stdout.read()
            if done.returncode:
                raise SystemExit(f"a run failed: {done.args}")
            out.write(line)
            out.flush()


def read(path): return [json.loads(line) for line in open(path)]


def score(r):
    """For tuning: first how often it wins, then simulated moves, then updates."""
    return (0, r["done"]["moves"], r["done"]["updates"]) if r["done"] else (1, -r["wins"], r["spent"]["updates"])


def chosen(path):
    """The setting with the best median for every world and student"""
    by = {}
    for r in read(path):
        by.setdefault((r["world"], r["student"]), {}).setdefault(json.dumps(r["setting"]), []).append(score(r))
    return {k: json.loads(min(v, key=lambda s: sorted(v[s])[len(v[s]) // 2])) for k, v in by.items()}


def middle(values): return f"{statistics.median(values):,.0f} ({min(values):,.0f} to {max(values):,.0f})"


def table(path):
    rows = read(path)
    print("| World | Student | Setting | Runs that got to 95% | Simulated moves | Updates | Seconds | Games won at the end |\n|---|---|---|---:|---:|---:|---:|---:|")
    for world in dict.fromkeys(r["world"] for r in rows):
        by = {s: {r["seed"]: r for r in rows if (r["world"], r["student"]) == (world, s)} for s in STUDENTS}
        for who, runs in by.items():
            done = [r["done"] for r in runs.values() if r["done"]]
            if runs:
                cells = [middle([d[k] for d in done]) if done else "" for k in ("moves", "updates", "seconds")]
                wins = [100 * r["wins"] for r in runs.values()]
                print(f"| {world} | {who} | {', '.join(f'{k} {v}' for k, v in next(iter(runs.values()))['setting'].items())} | {len(done)} of {len(runs)} | {' | '.join(cells)} | {middle(wins)}% |")
        for other in STUDENTS:
            if other != "gradient" and by[other] and by["gradient"]:
                both = [s for s in by["gradient"] if s in by[other]]
                fewer = sum(score(by["gradient"][s])[:2] < score(by[other][s])[:2] for s in both)
                better = sum(by["gradient"][s]["wins"] > by[other][s]["wins"] for s in both)
                print(f"<!-- {world}: gradient against {other}: fewer moves in {fewer} of {len(both)}, more games won at the end in {better} of {len(both)} -->")


if __name__ == "__main__":
    how, *rest = sys.argv[1:]
    if how == "run":
        world, who, seed, *setting = rest
        print(json.dumps(run(world, who, int(seed), json.loads(setting[0]) if setting else SETTINGS[who][-1])))
    elif how == "tune":
        every(rest[0], [(w, s, seed, json.dumps(x)) for w in rest[1:] for seed in TUNE for s in STUDENTS for x in SETTINGS[s]])
    elif how == "study":
        best = chosen(rest[1])
        every(rest[0], [(w, s, seed, json.dumps(best[w, s])) for w in rest[2:] for seed in SEEDS for s in STUDENTS])
    elif how == "block":
        print(json.dumps(block(rest[0])))
    elif how == "blocks":
        every(rest[0], [(name,) for name in teachable()], how="block")
    elif how == "blocks-table":
        blocks_table(rest[0])
    else:
        table(rest[0])
