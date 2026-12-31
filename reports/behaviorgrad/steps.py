"""Does a student learn a whole program better if it is shown every step? The protocol, the predictions and the results are in docs/research/steps.md.
Run from the repository root:

    export JAX_PLATFORMS=cpu PYTHONPATH=.
    python reports/behaviorgrad/steps.py run shortest "all four" 10 10      # program, student, runs of the program, seed
    python reports/behaviorgrad/steps.py study OUT.jsonl                    # everything, seeds 10 to 19. AT_ONCE processes at a time
    python reports/behaviorgrad/steps.py table OUT.jsonl
"""
import json
import os
import statistics
import subprocess
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from behaviorgrad.calculation import LEFT_OUT, compiled, teach as calculate
from behaviorgrad.programs import matching, roads, tables
from behaviorgrad.steps import FLAGS, Parts, teach

PROGRAMS = {  # name: (as it is taught, larger)
    "shortest": (roads.shortest, lambda: roads.ways(10)),
    "align": (matching.align, lambda: matching.rows(8)),
    "best stretch": (tables.best_stretch, lambda: tables.stretches(15)),
    "project": (tables.project, lambda: tables.plans(12, tables.MORE_NEEDS)),
    "no neighbours": (tables.no_neighbours, lambda: tables.picks(15)),
    "matrix chain": (tables.matrix_chain, lambda: tables.chains(7)),
    "income tax": (tables.income_tax, None),
    "knapsack": (tables.knapsack, lambda: tables.bags((2, 5, 1, 4, 3, 2, 6), 12)),
}
NEW = list(PROGRAMS)[2:]
SHOWN = {
    "result": (),
    "steps": ("steps",),
    "steps, options": ("steps", "options"),
    "reads": ("reads",),
    "steps, reads": ("steps", "reads"),
    "steps, options, reads": ("steps", "options", "reads"),
    "all four": ("steps", "options", "reads", "slopes"),
}
STUDENTS = ["today", *SHOWN, "one network"]
RUNS, SEEDS = (10, 50), range(10, 20)


class One(Parts):
    """One network for all lines of code and all three questions. The first inputs say which question it is."""
    def init(self, key):
        d = self.desk
        n = 3 + len(d.lines) + d.at + d.names + 2 * FLAGS + d.hands
        out = d.hands * (d.far + len(d.tables)) + 2
        keys, sizes = jax.random.split(key, 3), (n, self.width, self.width, out)
        return dict(net=[(jax.random.normal(k, (a, b)) * (1 if i < 2 else .1) / a ** .5, jnp.zeros(b)) for i, (k, a, b) in enumerate(zip(keys, sizes, sizes[1:]))], sharp=jnp.zeros(()))

    def _ask(self, p, question, line, where, name, numbers):
        lead = jnp.broadcast_shapes(where.shape[:-1], name.shape[:-1], numbers.shape[:-1])
        wide = lambda v: jnp.broadcast_to(v, lead + v.shape[-1:])
        x = jnp.concatenate([wide(jnp.eye(3)[question]), wide(jnp.eye(len(self.desk.lines))[line]), wide(where), wide(name), wide(numbers)], -1)
        for i, (w, b) in enumerate(p["net"]):
            x = x @ w + b
            x = jax.nn.softplus(x) if i < 2 else x
        return x

    def _where(self, line, where): return (where - self.sizes["where"][line]) / self.sizes["wheres"][line]

    def look(self, p, q):
        d = self.desk
        out = jax.vmap(lambda line, where, name: self._ask(p, 0, line, self._where(line, where), name, jnp.zeros((1, d.hands))))(q["line"], q["where"], q["name"])
        most = jnp.maximum(q["index"].max(), 1)
        at = out[..., :d.hands * d.far].reshape(*out.shape[:-1], d.hands, d.far) * most
        table = out[..., d.hands * d.far:-2].reshape(*out.shape[:-1], d.hands, len(d.tables))
        near = -((at[..., None, :] - q["index"]) ** 2 * q["real"]).sum(-1) * jnp.exp(p["sharp"])
        return jax.nn.log_softmax(jnp.where(q["sees"][:, None, None], near + table @ q["table"].T, -1e9))

    def calculate(self, p, line, where, read, told=None):
        z = self.sizes
        return self._ask(p, 1, line, self._where(line, where), jnp.zeros((1, 2 * FLAGS)), (read - z["read"][line]) / z["reads"][line])[..., -2] * z["gives"][line] + z["give"][line]

    def choose(self, p, line, ok, gives):
        z, d = self.sizes, self.desk
        mean = jnp.where(ok, gives, 0).sum(-1, keepdims=True) / jnp.maximum(ok.sum(-1, keepdims=True), 1)
        gives = (gives - jnp.where(d.fits[line], z["give"][line], mean)) / z["gives"][line]
        numbers = jnp.concatenate([gives[..., None], jnp.zeros((*gives.shape, d.hands - 1))], -1)
        return jax.nn.log_softmax(jnp.where(ok, self._ask(p, 2, line, jnp.zeros((1, d.at + d.names)), jnp.zeros((1, 2 * FLAGS)), numbers)[..., -1], -1e9))

    def rare(self, p):
        """Telling options and steps apart by name costs a little, as for the three parts"""
        start = 3 + len(self.desk.lines) + self.desk.at + self.desk.names
        return jnp.abs(p["net"][0][0][start:start + 2 * FLAGS]).sum()


def run(name, who, runs, seed):
    """Average error on 1,000 new inputs, divided by the standard deviation of the results"""
    f, larger = PROGRAMS[name]
    began, out = time.time(), dict(program=name, student=who, runs=runs, seed=seed)
    if who == "today":
        t = calculate(f, runs, seed, guide="gradient" if compiled(f).left_out <= LEFT_OUT else "true", tests=1000)  # the default of bg.teach when this was measured
        return out | dict(error=t.error / t.spread, seconds=round(time.time() - began, 1))
    x = compiled(f).draw(np.random.default_rng(seed), runs)
    t = teach(f, x, seed, SHOWN.get(who, SHOWN["all four"]), student=One if who == "one network" else Parts, simple=False)  # only networks, as when this was measured
    error, spread = t.error(seed=seed)
    out |= dict(error=error / spread, finds=t.finds, seconds=round(time.time() - began, 1))
    if larger:
        error, spread = t.error(larger(), seed=seed)
        out["larger"] = error / spread
    return out


def study(path, at_once=int(os.environ.get("AT_ONCE", os.cpu_count()))):
    """One process for every program, student and number of runs, with the ten seeds one after the other. The slow ones first."""
    jobs = [(p, s, n) for p in ("knapsack", "align", *(p for p in PROGRAMS if p not in ("knapsack", "align"))) for n in RUNS for s in STUDENTS]
    running, failed = [], 0
    with open(path, "a") as out:
        while jobs or running:
            while jobs and len(running) < at_once:
                running.append(subprocess.Popen([sys.executable, __file__, "seeds", *map(str, jobs.pop(0))], stdout=subprocess.PIPE, text=True))
            done = next((p for p in running if p.poll() is not None), None)
            if done is None:
                time.sleep(.2)
                continue
            running.remove(done)
            failed += bool(done.returncode)
            if done.returncode:
                print(f"FAILED: {done.args[2:]}", file=sys.stderr, flush=True)
            out.write(done.stdout.read())
            out.flush()
    print(f"{failed} failed")


def table(path):
    rows = [json.loads(line) for line in open(path)]
    by = {}
    for r in rows:
        by.setdefault((r["program"], r["runs"], r["student"]), []).append(r)
    say = lambda v: f"{statistics.mean(v):.3f} ({min(v):.3f} to {max(v):.3f})" if v else ""
    for what in ("error", "larger"):
        for runs in RUNS:
            print(f"\n{'Error on new inputs' if what == 'error' else 'Error on larger inputs than taught'}, {runs} runs: mean of 10 trainings (smallest to largest)\n\n| Program | " + " | ".join(STUDENTS) + " |\n|---|" + "---:|" * len(STUDENTS))
            for p in PROGRAMS:
                cells = [say([r[what] for r in by.get((p, runs, s), []) if what in r]) for s in STUDENTS]
                if any(cells):
                    print(f"| {p} | " + " | ".join(cells) + " |")
    get = lambda p, n, s, what="error": [r[what] for r in by.get((p, n, s), []) if what in r]
    mean = lambda *a: statistics.mean(get(*a))
    print("\n1.", {p: f"{sum(e < .05 for e in get(p, 10, 'all four'))} of {len(get(p, 10, 'all four'))} below .05" for p in ("shortest", "align")})
    print("2.", {(p, s): round(min(get(p, 10, s)), 3) for p in ("shortest", "align") for s in ("result", "steps", "steps, options")}, "smallest errors without `reads`")
    print("3.", {p: round(mean(p, 50, "all four"), 3) for p in NEW}, "mean below .10?")
    print("4.", {p: round(mean(p, 50, "all four") / mean(p, 50, "steps, options, reads"), 2) for p in NEW}, "mean error with slopes / without")
    print("5.", {p: round(mean(p, 10, "all four", "larger"), 3) for p in ("shortest", "align")}, "larger, 10 runs")
    print("6.", {p: (sum(e < .05 for e in get(p, 10, "one network")), round(mean(p, 10, "one network", "larger"), 3)) for p in ("shortest", "align")}, "one network: trainings below .05, larger")
    print("7. knapsack", round(mean("knapsack", 50, "all four"), 3))
    print("\nseconds per training:", round(statistics.mean(r["seconds"] for r in rows), 1), "trainings:", len(rows))


if __name__ == "__main__":
    how, *rest = sys.argv[1:]
    if how == "run":
        print(json.dumps(run(rest[0], rest[1], int(rest[2]), int(rest[3]))))
    elif how == "seeds":
        for seed in SEEDS:
            print(json.dumps(run(rest[0], rest[1], int(rest[2]), seed)), flush=True)
    elif how == "study":
        study(rest[0])
    else:
        table(rest[0])
