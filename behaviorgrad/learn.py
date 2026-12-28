"""Teach a student from a program. The student plays, every state it really reaches is judged, and it learns from the judgement of every option.

    taught = teach(MakeTool)
    taught.wins                     share of games won at the end
    taught.choose(state)            the move the student makes
    taught.history, taught.cost     wins against cost, and where the cost went

Which signal is used depends on what the program allows (see solve.py):
  - values for every option, from solving, a grid, a search or a coach: the student's odds move towards the options that keep the best outcome,
  - only stages, with continuous controls: the program itself is differentiated through time.
"""
from collections import Counter
import functools
import math
import random
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .batch import batch
from .grid import Grid
from .tries import Tries, _dice
from .program import task
from .solve import GAMMA, Coach, Search, Solution, Stages, TooLarge

DEAD = 20.  # a move that loses the game counts as a mistake of this many steps


class Net:
    """A small network from what a student sees to one number per option. Any object with init(key, seen) and apply(params, seen) will do."""
    def __init__(self, outputs, hidden=(64, 64)):
        self.outputs, self.hidden = outputs, hidden

    def init(self, key, seen):
        sizes = [seen.shape[-1], *self.hidden, self.outputs]
        keys = jax.random.split(key, len(sizes))
        scale = [1.] * len(self.hidden) + [.01]  # no opinion at the start
        return [(jax.random.normal(k, (a, b)) * c / math.sqrt(a), jnp.zeros(b)) for k, a, b, c in zip(keys, sizes, sizes[1:], scale)]

    def apply(self, params, seen):
        for w, b in params[:-1]:
            seen = jnp.tanh(seen @ w + b)
        w, b = params[-1]
        return seen @ w + b


# Losses. Rows are states, columns are options. steps: to win after each option, inf if the game is lost.

def regrets(steps):
    """Steps that each option costs, up to DEAD. Nothing can be learnt where every option loses: zero."""
    top = steps.min(1, keepdims=True)
    return jnp.where(jnp.isfinite(top), jnp.minimum(jnp.where(jnp.isfinite(steps), steps - jnp.where(jnp.isfinite(top), top, 0), DEAD), DEAD), 0.)


def best_loss(scores, steps):
    """-log of the odds of picking any of the best options. Equally good options are never played off against each other."""
    good = regrets(steps) < 1e-3
    odds = jax.nn.log_softmax(scores)
    return -jax.nn.logsumexp(jnp.where(good, odds, -jnp.inf), 1)


def regret_loss(scores, steps):
    """Steps lost on average by picking with the student's odds."""
    return (jax.nn.softmax(scores) * regrets(steps)).sum(1) / DEAD


LOSSES = dict(best=best_loss, regret=regret_loss)


class Taught(NamedTuple):
    wins: float
    choose: object
    params: object
    history: list
    cost: dict
    teacher: str

    def __repr__(self):
        return f"wins {self.wins:.0%} of games, taught by {self.teacher}. Cost: " + ", ".join(f"{v:,} {k}" for k, v in self.cost.items())


def _labels(teacher, b, rows, moves):
    """Steps to win after every option, for a batch of states."""
    if isinstance(teacher, (Grid, Tries)):
        worth = _whole(teacher.worths, rows)
        with np.errstate(divide="ignore"):
            return np.where(worth > 1e-9, np.log(np.maximum(worth, 1e-30)) / math.log(GAMMA), np.inf)
    out = []
    for s in b.unpack(rows):
        k = s.key()
        if k not in teacher.judged:
            teacher.judged[k] = [teacher.after(s, m) for m in moves]
        out.append(teacher.judged[k])
    return np.array(out, np.float32)


def _whole(f, rows):
    """f on a batch of any size, compiled only for powers of two."""
    n = len(rows["stage"])
    size = 1 << max(6, (n - 1).bit_length())
    padded = {k: jnp.asarray(np.concatenate([v, np.repeat(v[:1], size - n, 0)])) for k, v in rows.items()}
    return np.asarray(f(padded))[:n]


def _pick_teacher(t, cells):
    if t.controls:
        try:
            return Grid(t, cells)
        except TooLarge:
            if t.coach:
                return Coach(t)
        try:
            return Tries(t)
        except TooLarge:
            return Stages(t)
    try:
        return Solution(t)
    except TooLarge:
        return None  # solve what the student meets, start by start


def teach(program, budget=None, seed=0, student=None, teacher=None, losses=("best", "regret"), games=64, updates=20, rows=256, rate=3e-3, cells=20_000, until=1., verbose=False):
    """Teach until the student wins `until` of its games twice in a row, or until `budget` moves have been simulated. Solving counts too."""
    t, b = task(program), batch(program)
    teacher = teacher or _pick_teacher(t, cells)
    budget = budget or (1_000_000_000 if isinstance(teacher, Tries) else 1_000_000)  # trying out needs many moves, but they are cheap
    if teacher and teacher.kind == "surrogate":
        return _through_time(t, b, budget, seed, student, games, rate, until, verbose)
    moves = getattr(teacher, "moves", None) or t.settings()
    options = jnp.array([[float(v) for _, v in m.args] for m in moves]) if t.controls else jnp.arange(len(moves))
    student = student or Net(len(moves))
    limit = t.limit or _limit(t, teacher)
    rng, key, cost = random.Random(seed), jax.random.key(seed), Counter({"moves simulated": teacher.cost if teacher else 0, "states judged": 0, "updates": 0})
    first = b.pack([t.start(rng)])
    params = student.init(key, b.see(first))
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(rate))
    held = opt.init(params)

    @functools.partial(jax.jit, static_argnums=3)
    def run(params, s, key, best):
        def move(s, key):
            a, c = jax.random.split(key)
            scores = student.apply(params, b.see(s))
            pick = scores.argmax(1) if best else jax.random.categorical(a, scores)
            new, paid = b.step_and_cost(s, options[pick], jax.random.split(c, games))
            return new, (s, pick, paid)
        end, seen = jax.lax.scan(move, s, jax.random.split(key, limit))
        return end, seen

    def loss(params, seen, steps):
        scores = student.apply(params, seen)
        each = sum(LOSSES[k](scores, steps) for k in losses)
        return each.mean(), each

    @jax.jit
    def update(params, held, seen, steps):
        grad, each = jax.grad(loss, has_aux=True)(params, seen, steps)
        step, held = opt.update(grad, held)
        return optax.apply_updates(params, step), held, each

    seen_all, steps_all, worth_all = None, None, None
    surpass = (teacher.kind if teacher else "exact") != "exact" and not _dice(b, first, options)  # one lucky game would prove nothing
    known, history, good = {}, [], 0  # known: where a state stands in the lessons
    while True:
        starts = [t.start(rng) for _ in range(games)]
        key, k1, k2, k3 = jax.random.split(key, 4)
        s = b.pack(starts)
        end, _ = run(params, s, k1, True)
        wins = float((end["stage"] == b.win).mean())
        history.append((cost["moves simulated"], wins))
        if verbose:
            print(f"{cost['moves simulated']:>10,} moves  {wins:.0%} won", flush=True)
        good = good + 1 if wins >= until else 0
        if good == 2 or cost["moves simulated"] >= budget:
            break
        judge = teacher or _fresh(t, starts)
        before = 0 if teacher is None else judge.cost
        end, (seen, pick, paid) = run(params, s, k2, False)
        flat = {k: np.asarray(v).reshape(-1, *v.shape[2:]) for k, v in seen.items()}
        live = flat["stage"] < b.win
        cost["moves simulated"] += int(live.sum())
        flat = {k: v[live] for k, v in flat.items()}
        # what the student really needed from each state to the win, with the option it took
        needed = np.where(np.asarray(end["stage"]) == b.win, np.cumsum((np.asarray(paid) * (np.asarray(seen["stage"]) < b.win))[::-1], 0)[::-1], np.inf).reshape(-1)[live]
        pick = np.asarray(pick).reshape(-1)[live]
        # each distinct state once
        raw = np.concatenate([v.reshape(len(v), -1).astype(np.float64) for v in flat.values()], 1)
        _, once = np.unique(raw, axis=0, return_index=True)
        once = [i for i in np.sort(once) if raw[i].tobytes() not in known]
        if isinstance(teacher, Tries) and len(once) > 64:  # judging a state is the expensive part
            once = rng.sample(once, 64)
        known.update((raw[i].tobytes(), None) for i in once)
        if once:
            new = {k: v[once] for k, v in flat.items()}
            steps = _labels(judge, b, new, moves)
            cost["states judged"] += len(once)
            cost["moves simulated"] += judge.cost - before
            if surpass:
                better = needed[once] < steps[np.arange(len(once)), pick[once]] - .5
                steps[better, pick[once][better]] = needed[once][better]
                cost["lessons improved by the student"] += int(better.sum())
            useful = np.isfinite(steps).any(1)
            known.update((raw[i].tobytes(), (0 if seen_all is None else len(seen_all)) + n) for n, i in enumerate(np.array(once)[useful]))
            seen = _whole(b.see, new)[useful]
            steps = steps[useful]
            fresh = np.full(len(steps), 10.)
            if seen_all is None:
                seen_all, steps_all, worth_all = seen, steps, fresh
            else:
                seen_all, steps_all, worth_all = np.concatenate([seen_all, seen]), np.concatenate([steps_all, steps]), np.concatenate([worth_all, fresh])
        if seen_all is None or not len(seen_all):
            continue
        if surpass:  # the teacher only estimates. Where the student won faster, its own game is the new standard
            for i in np.flatnonzero(np.isfinite(needed)):
                at = known.get(raw[i].tobytes())
                if at is not None and needed[i] < steps_all[at, pick[i]] - .5:
                    steps_all[at, pick[i]] = needed[i]
                    worth_all[at] = 10.
                    cost["lessons improved by the student"] += 1
        draw = np.random.default_rng(rng.getrandbits(32))
        for _ in range(updates):  # practise what is still wrong more often
            p = worth_all + .1 * worth_all.mean() + 1e-6
            i = draw.choice(len(p), rows, p=p / p.sum())
            params, held, each = update(params, held, seen_all[i], steps_all[i])
            worth_all[i] = np.asarray(each)
            cost["updates"] += 1

    @jax.jit
    def score(params, s): return student.apply(params, b.see(s))[0]
    return Taught(wins, lambda state: moves[int(score(params, b.pack([state])).argmax())], params, history, dict(cost), _name(teacher))


def _name(teacher):
    return {Solution: "an exact solution", Grid: "a grid", Search: "a search", Tries: "trying out plans", Coach: "the author's coach", Stages: "the stages, through time"}.get(type(teacher), "exact solutions of the games it meets")


def _fresh(t, starts):
    try:
        return Solution(t, starts, 50_000)
    except TooLarge:
        return Search(t)


def _limit(t, teacher):
    far = [f for f in getattr(teacher, "far", []) if f < math.inf]
    return int(2 * max(far)) + 1 if far else 100


def _through_time(t, b, budget, seed, student, games, rate, until, verbose):
    """Differentiate the program itself. The score is the average number of stages left during the run, so an early win counts more.
    No gradient passes a change of stage: each stage is learnt for itself, and half of the games start in the middle of the world, at any stage."""
    student = student or Net(len(t.controls))
    low, high = (jnp.array([getattr(k, e) for k in t.controls.values()], jnp.float32) for e in ("low", "high"))
    rng, key, limit = random.Random(seed), jax.random.key(seed), t.limit or 100
    act = lambda params, s: (low + high) / 2 + (high - low) / 2 * jnp.tanh(student.apply(params, b.see(s)))
    params = student.init(key, b.see(b.pack([t.start(rng)])))
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(rate * 3))
    held = opt.init(params)

    def run(params, s, key, noise):
        def move(s, key):
            a, c = jax.random.split(key)
            u = act(params, s)
            u = jnp.clip(u + noise * (high - low) / 2 * jax.random.normal(a, u.shape), low, high)
            new = b.step(s, u, jax.random.split(c, games))
            changed = new["stage"] != s["stage"]
            new = {k: jnp.where(changed.reshape(-1, *[1] * (v.ndim - 1)), jax.lax.stop_gradient(v), v) if v.dtype == jnp.float32 else v for k, v in new.items()}
            return new, b.ahead(new)
        end, left = jax.lax.scan(move, s, jax.random.split(key, limit))
        return left.mean(), end["stage"] == b.win

    def middle():
        s = t.start(rng)
        for k, kind in t.fields.items():
            if None not in (getattr(kind, "low", 0), getattr(kind, "high", 0)):
                setattr(s, k, kind.draw(rng))
        s._stage = rng.choice(t.stages)
        return s

    @jax.jit
    def update(params, held, s, key):
        grad, _ = jax.grad(run, has_aux=True)(params, s, key, .1)
        grad = jax.tree.map(jnp.nan_to_num, grad)
        step, held = opt.update(grad, held)
        return optax.apply_updates(params, step), held

    check = jax.jit(lambda params, s, key: run(params, s, key, 0.)[1].mean())
    cost, history, good = Counter({"moves simulated": 0, "updates": 0}), [], 0
    while True:
        key, k1 = jax.random.split(key)
        wins = float(check(params, b.pack([t.start(rng) for _ in range(games)]), k1))
        history.append((cost["moves simulated"], wins))
        if verbose:
            print(f"{cost['moves simulated']:>10,} moves  {wins:.0%} won", flush=True)
        good = good + 1 if wins >= until else 0
        if good == 2 or cost["moves simulated"] >= budget:
            break
        for _ in range(10):
            key, k1 = jax.random.split(key)
            params, held = update(params, held, b.pack([t.start(rng) if i % 2 else middle() for i in range(games)]), k1)
            cost["moves simulated"] += games * limit
            cost["updates"] += 1

    one = jax.jit(lambda params, s: act(params, s)[0])
    name, = t.actions
    choose = lambda state: t.move(name, **{k: min(max(float(v), kind.low), kind.high) for (k, kind), v in zip(t.controls.items(), one(params, b.pack([state])))})
    return Taught(wins, choose, params, history, dict(cost), _name(Stages(t)))
