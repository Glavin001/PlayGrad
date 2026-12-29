"""Does the gradient of winning teach better than rewards, and than best moves? The protocol and the results are in docs/research/gradient.md.
Run from the repository root:

    export JAX_PLATFORMS=cpu PYTHONPATH=.
    python reports/behaviorgrad/gradients.py run Doors gradient 10            # one run: world, student, seed
    python reports/behaviorgrad/gradients.py tune OUT.jsonl World ...         # seeds 100 to 102, every setting
    python reports/behaviorgrad/gradients.py study OUT.jsonl TUNED.jsonl World ...   # seeds 10 to 19, the best setting of each student
    python reports/behaviorgrad/gradients.py table OUT.jsonl
    python reports/behaviorgrad/gradients.py books-tune TUNED.jsonl           # recipe books: the learning rate of the two gradient students
    python reports/behaviorgrad/gradients.py books OUT.jsonl TUNED.jsonl      # four students, seeds 10 to 19. table shows them
    python reports/behaviorgrad/gradients.py rules OUT.jsonl                  # product and shortest: tuning, then seeds 10 to 19
    python reports/behaviorgrad/gradients.py rules-table OUT.jsonl
    python reports/behaviorgrad/gradients.py blocks OUT.jsonl                 # test 3: does the gradient of every building block teach?
    python reports/behaviorgrad/gradients.py blocks-table OUT.jsonl
    python reports/behaviorgrad/gradients.py pairs OUT.jsonl 7                # when to leave the gradient out: 40 programs of two blocks. 8: the second set
    python reports/behaviorgrad/gradients.py pairs-table OUT.jsonl .05        # with the limit of the first rule. 1: of the second
"""
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time

BUDGET = 1_000_000  # simulated moves in one run
TESTS, ENOUGH, MINUTES = 1000, .95, 10
STUDENTS = "PPO", "best moves", "gradient", "plain gradient"
RATES = .001, .003, .01
SETTINGS = {"PPO": [dict(rate=r, games=g) for r in RATES for g in (8, 64, 512)], **{s: [dict(rate=r) for r in RATES] for s in STUDENTS[1:]}}
TUNE, SEEDS = range(100, 103), range(10, 20)


def find(name):
    from behaviorgrad.programs.addition import Adder
    from behaviorgrad.programs.delivery import Deliver
    from behaviorgrad.programs.doors import Doors
    from behaviorgrad.programs.run_up import JustGo
    from behaviorgrad.programs.workshop import MakeTool
    return {p.__name__: p for p in (Adder, Deliver, Doors, JustGo, MakeTool)}[name]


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
    """Tests a student along the way, whenever its moves or its updates have grown by 2%. It is done when it wins 95% of the games in two tests in a row."""
    def __init__(self, test, moves=BUDGET, updates=20_000):
        self.test, self.most, self.updates, self.history, self.began, self.testing = test, moves, updates, [], time.time(), 0.
        self.done, self.last = None, (-1, -1)

    def __call__(self, params, cost):
        now = cost["moves simulated"], cost["updates"]
        end = now[0] >= self.most or now[1] >= self.updates or time.time() - self.began > MINUTES * 60
        if not end and all(a <= 1.02 * b for a, b in zip(now, self.last)):
            return False
        self.last, at = now, time.time()
        wins = self.test(params)
        self.testing += time.time() - at
        spent = dict(moves=int(cost["moves simulated"]), updates=int(cost["updates"]), seconds=round(time.time() - self.began - self.testing, 2))
        if self.done is None and self.history and min(wins, self.history[-1][1]) >= ENOUGH:
            self.done = spent
        self.history.append((spent["moves"], wins, spent["updates"]))
        self.spent = spent
        return self.done is not None or end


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


BOOKS = {"PPO": "win", "best moves": "all but steps"}  # the students of recipes.py, with the settings that were tuned there


def books(who, seed, setting=None, most=BUDGET):
    """How many simulated moves until 90% of the unseen books are won, in two tests in a row"""
    import recipes
    began, setting, unseen = time.time(), setting or {}, lambda x: x["unseen"]
    if who in BOOKS:
        def stop(history): return min((unseen(h[2]) for h in history[-2:])) >= 90 and len(history) > 1
        r = recipes.run(BOOKS[who], seed, budget=most, every=1, stop=stop)
        history, updates = [(m, unseen(s) / 100, s["longer"] / 100) for m, _, s in r["history"]], r["updates"]
        setting = dict(rate=r["rate"])
    else:
        import behaviorgrad as bg
        from behaviorgrad import learn
        from behaviorgrad.programs.recipes import Book
        learn.STUCK = math.inf
        test, history = books_test(), []

        def watch(params, cost):
            s = test(params)
            history.append((cost["moves simulated"], s["unseen"], s["longer"]))
            watch.updates = cost["updates"]
            return len(history) > 1 and min(h[1] for h in history[-2:]) >= .9 or cost["updates"] >= 20_000 or time.time() - began > MINUTES * 60
        bg.teach(Book, guide="gradient", losses=("sized" if who == "gradient" else "plain",), teacher=books_pool(seed), student=Reader(), seed=seed, budget=most, until=2., watch=watch, **setting)
        updates = watch.updates
    done = len(history) > 1 and min(h[1] for h in history[-2:]) >= .9
    spent = dict(moves=int(history[-1][0]), updates=int(updates), seconds=round(time.time() - began, 1))
    return dict(world="Recipe books", student=who, seed=seed, setting=setting, done=spent if done else None, wins=history[-1][1], longer=history[-1][2], best=max(h[1] for h in history),
                spent=spent, history=history[::max(1, len(history) // 50)])


# Calculations

RUNS_OF = 50, 200, 1000, 5000
SAYS = "results", "steps", "gradient", "more results", "more results, larger batches"


def _shortest():
    """The shortest way as it was written for this study, with every step named by hand"""
    import behaviorgrad as bg
    from behaviorgrad.programs.roads import PLACES
    roads = [(i, j) for i in range(PLACES) for j in range(i + 1, PLACES)]

    @bg.rule
    def shortest(slow: bg.Many(bg.Real(1, 5, "min per km"), len(roads))):
        minutes = {road: s * (road[1] - road[0]) ** .8 for road, s in zip(roads, slow)}
        first = [0.]
        for j in range(1, PLACES):
            first.append(bg.min(*(first[i] + minutes[i, j] for i in range(j))))
            bg.step(first=first[j])
        return first[-1]
    return shortest


def calculate(task, who, runs, rate, seeds, updates=4000):
    """Errors on 4,000 new inputs, divided by the standard deviation of the results"""
    from behaviorgrad.calculation import compiled, teach
    from behaviorgrad.learn import Net
    from behaviorgrad.programs.product import product
    from behaviorgrad.programs.roads import PLACES
    f = dict(product=product, shortest=_shortest())[task]
    numbers = 1 + len(compiled(f).parts)
    began, errors = time.time(), {}
    for seed in seeds:
        net = Net(PLACES if who == "steps" else 1, (128, 128))
        more = who.startswith("more")
        s = teach(f, runs * numbers if more else runs, seed, net, {"steps": "method", "gradient": "gradient"}.get(who, "true"), rate, updates, 256 * numbers if "batches" in who else 256)
        errors[seed] = s.error / s.spread
    return dict(task=task, student=who, runs=runs, rate=rate, errors=errors, seconds=round((time.time() - began) / len(seeds), 1))


def rules_table(path):
    rows = [r for r in read(path) if "10" in r["errors"]]
    for task in dict.fromkeys(r["task"] for r in rows):
        print(f"\n`{task}`\n\n| Learns from | " + " | ".join(f"{n:,} runs" for n in RUNS_OF) + " |\n|---|" + "---:|" * len(RUNS_OF))
        cells = {(r["student"], r["runs"]): r["errors"] for r in rows if r["task"] == task}
        for who in SAYS:
            if (who, RUNS_OF[0]) in cells:
                print(f"| {who} | " + " | ".join(f"{statistics.mean(cells[who, n].values()):.3f}" for n in RUNS_OF if (who, n) in cells) + " |")
        for other in SAYS:
            if other != "gradient" and (other, RUNS_OF[0]) in cells:
                print(f"<!-- gradient better than {other} in " + ", ".join(f"{sum(cells['gradient', n][s] < x for s, x in cells[other, n].items())} of 10 at {n}" for n in RUNS_OF if (other, n) in cells) + " -->")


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
    from behaviorgrad import learn
    from behaviorgrad.learn import Net
    learn.STUCK = math.inf  # here only the limits of the protocol end a run
    program = find(world)
    t = bg.task(program)
    options, limit = jnp.array([[float(v) for _, v in m.args] for m in t.settings()]) if t.controls else jnp.arange(len(t.moves)), t.limit or 100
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


def pair(i, draw=7):
    """Two building blocks, one after the other: a program that test 3 has not seen"""
    import sys as system
    system.path.insert(0, "tests")
    import numpy as np
    from behaviorgrad.blocks import BLOCKS
    from behaviorgrad.calculation import Rule, compiled, teach
    from test_bg_blocks import after
    found, rng, had = 0, random.Random(draw), set()
    while True:  # the i-th pair whose result varies, is finite, and has a gradient that is not always 0
        names = rng.choice(list(BLOCKS)), rng.choice(list(BLOCKS))
        f, kinds = after(BLOCKS[names[0]], BLOCKS[names[1]])
        f.kinds, f.hidden, f.seen = kinds, [], list(kinds)
        r = Rule(f)
        y, slope, known, _ = r.all(r.draw(np.random.default_rng(0), 256))
        if draw != 7 and names in had:  # the first set held one program twice
            continue
        had.add(names)
        if np.isfinite(y).all() and .01 < y.std() < 1e3 and (known & (slope != 0)).any():
            if found == i:
                break
            found += 1
    out = dict(block=", then ".join(names), left_out=compiled(f).left_out, errors={})
    for who, how in ("results", "true"), ("gradient", "gradient"):
        students = [teach(f, FEW, seed, guide=how, updates=1500) for seed in SEEDS]
        out["errors"][who] = [s.error / s.spread for s in students]
    return out


def pairs_table(path, limit=1.):
    rows = sorted(read(path), key=lambda r: r["left_out"])
    print("| Program | Left out by the gradient | 50 results | 50 results and gradients | Gradient better in |\n|---|---:|---:|---:|---:|")
    for r in rows:
        a, b = r["errors"]["results"], r["errors"]["gradient"]
        print(f"| {r['block']} | {r['left_out']:.1%} | {statistics.mean(a):.3f} | {statistics.mean(b):.3f} | {sum(y < x for x, y in zip(a, b))} of {len(a)} |")
    for name, pick in ("always results", lambda r: "results"), ("always the gradient", lambda r: "gradient"), (f"gradient if at most {limit:.0%} is missing", lambda r: "gradient" if r["left_out"] <= limit + .001 else "results"), ("the better one", lambda r: min(r["errors"], key=lambda k: statistics.mean(r["errors"][k]))):
        print(f"<!-- {name}: mean error {statistics.mean(statistics.mean(r['errors'][pick(r)]) for r in rows):.4f} -->")
    right = sum((statistics.mean(r["errors"]["gradient"]) < statistics.mean(r["errors"]["results"])) == (r["left_out"] <= limit + .001) for r in rows)
    print(f"<!-- this rule picks the better one in {right} of {len(rows)} -->")


def blocks_table(path):
    rows = read(path)
    print("| Block | Inputs | 50 results | 50 results and gradients | Gradient better in | As many results as numbers |\n|---|---:|---:|---:|---:|---:|")
    for r in rows:
        a, b, c = (r["errors"][k] for k in ("results", "gradient", "more results"))
        print(f"| {r['block']} | {r['inputs']} | {statistics.mean(a):.3f} | {statistics.mean(b):.3f} | {sum(y < x for x, y in zip(a, b))} of {len(a)} | {statistics.mean(c):.3f} |")


# Many runs

def every(path, jobs, at_once=int(os.environ.get("AT_ONCE", 3)), how="run"):
    """Runs all jobs in processes of their own and appends one line for each. A job that fails is named, and the others go on."""
    failed = 0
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
                failed += 1
                print(f"FAILED: {done.args[2:]}", file=sys.stderr, flush=True)
                continue
            out.write(line)
            out.flush()
    if failed:
        raise SystemExit(f"{failed} runs failed")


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
    print("| World | Student | Setting | Runs that finished | Simulated moves | Updates | Seconds | Games won at the end |\n|---|---|---|---:|---:|---:|---:|---:|")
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
    if how == "book":
        print(json.dumps(books(rest[0], int(rest[1]), json.loads(rest[2]))))
    elif how == "books-tune":
        every(rest[0], [(s, seed, json.dumps(dict(rate=r))) for seed in TUNE for s in ("gradient", "plain gradient") for r in RATES], how="book")
    elif how == "books":
        best = chosen(rest[1])
        every(rest[0], [(s, seed, json.dumps(best.get(("Recipe books", s), {}))) for seed in SEEDS for s in STUDENTS], how="book")
    elif how == "rule":
        task, who, runs, rate, seeds = rest
        print(json.dumps(calculate(task, who, int(runs), float(rate), json.loads(seeds))))
    elif how == "rules":
        jobs = [(t, s, n) for t in ("product", "shortest") for s in SAYS for n in RUNS_OF if (t, s) != ("product", "steps")]
        every(rest[0], [(*j, r, json.dumps(list(TUNE))) for j in jobs for r in RATES], how="rule")
        tuned = {}
        for r in read(rest[0]):
            tuned.setdefault((r["task"], r["student"], r["runs"]), {})[r["rate"]] = statistics.mean(r["errors"].values())
        every(rest[0], [(*j, min(tuned[j], key=tuned[j].get), json.dumps(list(SEEDS))) for j in jobs], how="rule")
    elif how == "rules-table":
        rules_table(rest[0])
    elif how == "run":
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
    elif how == "pair":
        print(json.dumps(pair(*map(int, rest))))
    elif how == "pairs":
        every(rest[0], [(i, rest[1]) for i in range(40)], how="pair")
    elif how == "pairs-table":
        pairs_table(rest[0], float(rest[1]))
    elif how == "blocks-table":
        blocks_table(rest[0])
    else:
        table(rest[0])
