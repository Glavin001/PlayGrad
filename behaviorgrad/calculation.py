"""Calculations: the gradient of a bg.rule, and a student that learns to calculate the same.

    bg.gradient(trip, SA=2, SB=6, AB=1, AT=7, BT=3)      how the result changes with every input. One backward pass gives all of them
                                                         .steps: every decision on the way, with what each option gives, what it read and its slopes
    bg.teach(trip, budget=50)                            learns from 50 runs of the program: every step of them, or their results and gradients if it cannot be taught in steps
    bg.teach(trip, budget=50, guide="steps")             learns every step of the program and then works through them by itself. See steps.py

The rule runs exactly. A whole number, a flag or a choice that runs into `//`, `%`, a comparison or a position has no derivative there:
bg.gradient says None and names the line, and bg.teach uses only the result for this input.
"""
from collections import Counter
import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .batch import Differs, _choose, _feature
from .check import spread
from .number import TAPE, WORDS, Pick, Tape, every, lift, plain
from .names import Follower
from .program import Choice, Many
from .reading import _names
from .record import NoDecision, NoSteps
from .rivals import _wrap, trace


def _stopped(tree, found, inside=False):
    """Every name that runs into a step of a formula: under // or %, or in the condition of a bg.where"""
    todo, seen = [(tree, inside)], set()
    while todo:
        tree, inside = todo.pop()
        if isinstance(tree, str) and inside:
            found.add(tree)
        elif isinstance(tree, tuple) and (id(tree), inside) not in seen:  # parts can be shared, so look at each only once
            seen.add((id(tree), inside))
            todo += [(part, inside or tree[0] in ("//", "%") or tree[0] in WORDS) for part in tree[1:]]
    return found


class Rule:
    """A bg.rule compiled: inputs as rows of numbers, one column for every number that goes in."""
    def __init__(self, f):
        self.f, self.parts, self.follower = f, spread(f.kinds, f.kinds), Follower(f)
        self.names = [k if i is None else f"{k}[{i}]" for k, i, _ in self.parts]
        self.jumps = np.array([isinstance(kind, Choice) or kind.whole for *_, kind in self.parts])  # whole numbers, flags and choices
        self.half = np.array([1. if isinstance(kind, Choice) or None in (kind.low, kind.high) else (kind.high - kind.low) / 2 for *_, kind in self.parts], np.float32)
        self._all = jax.jit(jax.vmap(self._one))
        self._forward = jax.jit(jax.vmap(jax.jacfwd(lambda x: self._run(x)[0])))
        self.results = jax.jit(jax.vmap(lambda x: self._run(x)[0]))
        self.see = lambda x: jnp.concatenate([jnp.atleast_1d(_feature(v)) for v in self._numbers(x)])

    def _numbers(self, x):
        return [Pick(jnp.int32(jax.lax.stop_gradient(v)), kind.options, n) if isinstance(kind, Choice) else kind.wrap(v, n) for v, n, (*_, kind) in zip(x, self.names, self.parts)]

    def named_numbers(self, numbers):
        """Numbers in the order of the columns, as the rule's own inputs"""
        numbers = iter(numbers)
        return {k: [next(numbers) for _ in range(kind.n)] if isinstance(kind, Many) else next(numbers) for k, kind in self.f.kinds.items()}

    def _ways(self, x):
        """Every way through the rule for one row"""
        named = self.named_numbers(self._numbers(x))

        def run():
            out = self.follower.run(named)
            return out, [(k, jnp.float32(v)) for k, v in TAPE.get().steps]
        return self.follower.settled(lambda: every(run))

    def _run(self, x):
        """(result, whether it has a derivative for each number, named steps) for one row"""
        paths = self._ways(x)

        def known(p):
            stopped = _stopped(getattr(lift(p.result[0]), "tree", None), functools.reduce(lambda a, f: _names(f[0].tree, a), p.asked, set()))
            return jnp.array([not (jump and n in stopped) and not isinstance(kind, Choice) for n, jump, (*_, kind) in zip(self.names, self.jumps, self.parts)])
        self.steps = [k for k, _ in paths[0].result[1]]
        same = all([k for k, _ in p.result[1]] == self.steps for p in paths)
        value = _choose(paths, lambda p: jnp.float32(plain(lift(p.result[0]))))
        steps = _choose(paths, lambda p: jnp.array([v for _, v in p.result[1]], jnp.float32)) if same and self.steps else jnp.zeros(0)
        return value, (_choose(paths, known), steps)

    def _one(self, x):
        (value, (known, steps)), slope = jax.value_and_grad(self._run, has_aux=True)(x)
        return value, slope, known, steps

    def all(self, x):
        """(results, slopes, whether there is a derivative, named steps) for many rows.
        A way through the rule that is not taken can hold a division by zero, and then the backward pass breaks: zero times infinity.
        The forward pass, one for every input, keeps the ways apart. It is slower, so only broken rows get it."""
        value, slope, known, steps = (np.asarray(v) for v in self._all(x))
        broken = np.flatnonzero((known & ~np.isfinite(slope)).any(1))
        if len(broken):
            slope = slope.copy()
            some = np.resize(broken, 1 << (len(broken) - 1).bit_length())  # few different sizes to compile
            slope[some] = np.asarray(self._forward(np.asarray(x)[some]))
        return value, slope, known, steps

    @functools.cached_property
    def left_out(self):
        """The share of the change of the result that the gradient does not contain, because the result jumps.
        On 64 straight lines between random inputs: |real change - slope added up along the line|, divided by |real change|. Whole numbers, flags and choices stay fixed on a line."""
        lines, points = 64, 65
        rng = np.random.default_rng(1)
        a, b = self.draw(rng, lines), self.draw(rng, lines)
        b = np.where(self.jumps, a, b).astype(np.float32)
        at = (np.arange(points, dtype=np.float32) + .5) / points
        _, slope, known, _ = self.all((a[:, None] + (b - a)[:, None] * at[None, :, None]).reshape(-1, a.shape[1]))
        slope = np.where(known & np.isfinite(slope), slope, 0).reshape(lines, points, -1)
        real = np.asarray(self.results(b), np.float64) - np.asarray(self.results(a), np.float64)
        return float(np.abs(real - (slope * (b - a)[:, None]).sum(2).mean(1)).mean() / max(np.abs(real).mean(), 1e-9))

    def rows(self, inputs):
        """A list of named inputs as an array"""
        return np.array([[float(kind.code(i[k] if at is None else i[k][at])) for k, at, kind in self.parts] for i in inputs], np.float32)

    def draw(self, rng, n):
        """n random questions. rng: from numpy"""
        columns = []
        for name, (*_, kind) in zip(self.names, self.parts):
            if not isinstance(kind, Choice) and None in (kind.low, kind.high):
                raise TypeError(f"{self.f.__name__}: {name} has no range to draw questions from")
            columns.append(rng.integers(len(kind.options), size=n) if isinstance(kind, Choice) else rng.integers(kind.low, kind.high + 1, n) if kind.whole else rng.uniform(kind.low, kind.high, n))
        return np.stack(columns, 1).astype(np.float32)

    def named(self, row):
        """One row as the rule's own inputs, in plain Python"""
        out = {}
        for v, (k, at, kind) in zip(row.tolist(), self.parts):
            v = kind.options[int(v)] if isinstance(kind, Choice) else int(v) if kind.whole else v
            out[k] = v if at is None else out.get(k, []) + [v]
        return out

    def agree(self, x):
        """Does the compiled rule give the same results as plain Python? Raises Differs if not."""
        for row, both in zip(x, np.asarray(self.results(x)).tolist()):
            given = self.named(row)
            alone = float(plain(self.f(**given)))
            if not abs(alone - both) <= 1e-4 * max(1, abs(alone)):
                near = [float(plain(self.f(**self.named(np.where(self.jumps, row, row + d * self.half))))) for d in (1e-6, -1e-6)]
                if not any(abs(v - both) <= 1e-3 * max(1, abs(v)) for v in near):  # rounding may decide a comparison that is exactly equal
                    raise Differs(f"{self.f.__name__}({given}): plain Python gives {alone:.6g}, compiled {both:.6g}. Please report this rule")

    def why(self, name, inputs):
        """The operation, with its line, that leaves this input without a derivative"""
        kind = next(kind for n, (*_, kind) in zip(self.names, self.parts) if n == name)
        if isinstance(kind, Choice):
            return f"{name} is a choice"
        for side in (1, -1):
            with Tape() as tape:
                tape.whole = tape.strict = True
                self.f(**_wrap(self.f, inputs, name, side))
            if tape.stops:
                return tape.stops[0]
        return "a step"


@functools.lru_cache(maxsize=None)
def compiled(f): return Rule(f)


class Slopes(dict):
    """{input: derivative of the result}. A row has a list. None: there is no derivative, and `why` names the operation and its line."""
    value = None
    why = {}
    rule = given = None

    @functools.cached_property
    def steps(self):
        """Every decision on the way to the result, see steps.View. NoSteps if the rule has none, or one that cannot be followed."""
        from .steps import views
        return views(self.rule, self.given)

    def __repr__(self):
        def say(k, v): return f"  {k}: " + (f"none, because of {self.why[k]}" if v is None else f"{v:+.4g}")
        def name(k, i): return k + self.rule.kinds[k].name(i)
        lines = [say(name(k, i), x) for k, v in self.items() if isinstance(v, list) for i, x in enumerate(v)] + [say(k, v) for k, v in self.items() if not isinstance(v, list)]
        out = [f"result {self.value:.6g}. One more of an input changes it by"] + lines
        try:
            steps, most = self.steps, 12
        except (NoSteps, RuntimeError):
            return "\n".join(out)
        out.append(f"{len(steps)} steps on the way. `>` marks the option that counts, brackets hold its slope for each number it read" + f". The last {most}, all are in .steps" * (len(steps) > most))
        return "\n".join(out + [repr(v) for v in steps[-most:]])


def slopes(f, **inputs):
    """bg.gradient for a rule."""
    if missing := [k for k in f.kinds if k not in inputs]:
        raise TypeError(f"{f.__name__} needs {', '.join(missing)}")
    inputs = {k: f.kinds[k].flat(v) if isinstance(f.kinds[k], Many) else v for k, v in inputs.items()}
    if trace(f, **inputs).blind:
        raise TypeError(f"{f.__name__} runs opaque code, which has no backward pass. bg.slope measures it from outside")
    r = compiled(f)
    value, slope, known, _ = (v[0].tolist() for v in r.all(r.rows([inputs])))
    out, why = Slopes(), {}
    for name, (k, at, _), s, ok in zip(r.names, r.parts, slope, known):
        s = s if ok else None
        out[k] = s if at is None else out.get(k, []) + [s]
        if not ok:
            why[name] = r.why(name, inputs)
    out.value, out.why, out.rule, out.given = value, why, f, inputs
    return out


# Teaching

class Calculator(NamedTuple):
    error: float     # average error on new inputs
    spread: float    # standard deviation of the results, to compare with
    answer: object   # answer(**inputs)
    params: object
    history: list    # (updates, error)
    cost: dict
    teacher: str
    on: object       # on(rows) -> answers, for many inputs at once
    steps: object = None  # with guide="steps": the student and what it can do, see steps.Taught

    def __repr__(self):
        return f"off by {self.error:.3g} on average on new inputs (the results spread by {self.spread:.3g}), taught by {self.teacher}. Cost: " + ", ".join(f"{v:,} {k}" for k, v in self.cost.items())


LEFT_OUT = 1.001  # above 100% the slope added up along a line is further from the real change of the result than 0 is. Results alone teach better then: docs/research/gradient.md
HOW = dict(true="results", gradient="results and the gradient", method="results and the author's steps", steps="every step of the program")


def teach(f, runs=1000, seed=0, student=None, guide="relax", rate=None, updates=None, rows=256, weight=1., verbose=False, tests=4000):
    """Learn a calculation from `runs` runs of the program with random inputs.
        "relax"     "steps" if every line of the program can be learned that way. bg.report names the lines that cannot, before any training.
                    Otherwise "gradient", or "true" if the gradient leaves out more than 100% of the change of the result, as with a % b
        "gradient"  loss = (student's result - result)^2 + weight * sum over inputs of (student's own gradient - gradient)^2
        "true"      only the first part
        "method"    the student also has to tell the steps that the author named with bg.step
        "steps"     another student, which works through every decision of the program by itself. Loss and student: steps.py. A rule without decisions is taught as with "relax"
    A student of your own is taught with "gradient" or "true", because "steps" needs its own kind.
    Results are divided by their standard deviation and inputs by half their range, so weight means the same for every rule."""
    from .learn import Net
    from .steps import obstacles
    if guide not in ("relax", *HOW):
        raise ValueError(f"for a calculation guide is one of relax, {', '.join(HOW)}")
    if f.hidden:
        raise TypeError(f"{f.__name__} has choices that a student has to work out ({', '.join(f.hidden)}). Write a rule that sets them")
    asked = dict(updates=updates, rate=rate)
    r, draw, updates, rate = compiled(f), np.random.default_rng(seed), updates or 4000, rate or 3e-3
    r.agree(r.draw(np.random.default_rng(0), 64))
    if guide == "relax" and student is None and not obstacles(f):
        guide = "steps"
    if guide == "steps":
        try:
            return _in_steps(f, r, draw, runs, seed, student, asked["updates"], asked["rate"], rows, verbose, tests)
        except NoDecision:
            guide, draw = "relax", np.random.default_rng(seed)
    checked = 0
    if guide == "relax":
        guide, checked = "gradient" if r.left_out <= LEFT_OUT else "true", 64 * 67
    x = jnp.asarray(r.draw(draw, runs))
    y, slope, known, steps = map(jnp.asarray, r.all(x))
    if guide == "method" and not steps.shape[1]:
        raise ValueError(f"{f.__name__} has no steps to follow. Name them with bg.step, the same ones in every way through the rule")
    good = jnp.isfinite(y) & jnp.isfinite(jnp.where(known, slope, 0)).all(1)
    cost = Counter({"runs of the program": runs, "updates": updates, "broken gradients": int((~good).sum())})
    if checked:
        cost["runs to look for jumps"] = checked
    x, y, slope, known, steps = (v[np.flatnonzero(np.asarray(good))] for v in (x, y, slope, known, steps))
    def size(v): return jnp.maximum(v.std(0), 1e-6)
    middle, wide, half = y.mean(), size(y), jnp.asarray(r.half)
    aim, g, side = (y - middle) / wide, jnp.where(known, slope, 0) * half / wide, (steps - steps.mean(0)) / size(steps) if steps.shape[1] else steps
    student = student or Net(1 + side.shape[1])
    params = student.init(jax.random.key(seed), r.see(x[0]))
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(optax.cosine_decay_schedule(rate, updates)))

    def says(params, x): return student.apply(params, r.see(x))

    def loss(params, i):
        out = jax.vmap(says, (None, 0))(params, x[i])
        total = ((out[:, 0] - aim[i]) ** 2).mean()
        if guide == "gradient":
            own = jax.vmap(jax.grad(lambda x: says(params, x)[0]))(x[i]) * half
            total += weight * (jnp.where(known[i], own - g[i], 0) ** 2).sum(1).mean()
        if guide == "method":
            total += weight * ((out[:, 1:] - side[i]) ** 2).mean()
        return total

    @functools.partial(jax.jit, static_argnums=2)
    def go(params, held, n, key):
        def one(c, key):
            step, held = opt.update(jax.grad(loss)(c[0], jax.random.randint(key, (rows,), 0, len(x))), c[1])
            return (optax.apply_updates(c[0], step), held), None
        return jax.lax.scan(one, (params, held), jax.random.split(key, n))[0]
    on = jax.jit(lambda params, x: jax.vmap(says, (None, 0))(params, x)[:, 0] * wide + middle)
    new = jnp.asarray(r.draw(np.random.default_rng(10 ** 6 + seed), tests))
    true, history, held = r.results(new), [], opt.init(params)
    for part in range(10):
        history.append((part * updates // 10, float(jnp.abs(on(params, new) - true).mean())))
        if verbose:
            print(f"{history[-1][0]:>6,} updates  off by {history[-1][1]:.4g}", flush=True)
        params, held = go(params, held, updates // 10, jax.random.fold_in(jax.random.key(seed), part))
    error = float(jnp.abs(on(params, new) - true).mean())
    return Calculator(error, float(true.std()), lambda **inputs: float(on(params, r.rows([inputs]))[0]), params, history + [(updates, error)], dict(cost), HOW[guide], lambda x: on(params, x))


def _in_steps(f, r, draw, runs, seed, student, updates, rate, rows, verbose, tests):
    from . import steps
    if student is not None:
        raise ValueError("with guide='steps' the student is the one of steps.py")
    taught = steps.teach(f, r.draw(draw, runs), seed, updates=updates, rate=rate, rows=min(rows, 64), verbose=verbose)
    error, wide = taught.error(tests=tests, seed=seed)
    cost = {"runs of the program": runs, "updates": taught.history[-1][0]}
    return Calculator(error, wide, lambda **inputs: float(taught.on(r.rows([inputs]))[0]), taught.params, taught.history, cost, HOW["steps"], taught.on, taught)
