"""Teach a student from a program. The student plays, every state it really reaches is judged, and it learns from the judgement of every option.

    taught = teach(MakeTool)
    taught.wins                     share of games won at the end
    taught.choose(state)            the move the student makes
    taught.history, taught.cost     wins against cost, and where the cost went

With guide="gradient" it learns from the gradient of its own win value, the same quantity that is measured in the end (see gradient.py).

Otherwise, which signal is used depends on what the program allows (see solve.py):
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

from .batch import _choose, _feature, batch
from .check import distance, flat, named, spread
from .gradient import Pool, sized, world
from .grid import Grid
from .tries import Tries, _dice
from .number import every
from .program import LOSE, WIN, Real, is_rule, task
from .solve import GAMMA, Coach, Search, Solution, Stages, TooLarge

DEAD = 20.  # a move that loses the game counts as a mistake of this many steps


class Net:
    """A small network from what a student sees to one number per option. Any object with init(key, seen) and apply(params, seen) will do.
    With a second output, both(params, seen) -> (scores, allowed), a student is also taught which options are allowed."""
    def __init__(self, outputs, hidden=(64, 64)):
        self.outputs, self.hidden = outputs, hidden

    def init(self, key, seen):
        sizes = [seen.shape[-1], *self.hidden, 2 * self.outputs]
        keys = jax.random.split(key, len(sizes))
        scale = [1.] * len(self.hidden) + [.01]  # no opinion at the start
        return [(jax.random.normal(k, (a, b)) * c / math.sqrt(a), jnp.zeros(b)) for k, a, b, c in zip(keys, sizes, sizes[1:], scale)]

    def both(self, params, seen):
        for w, b in params[:-1]:
            seen = jnp.tanh(seen @ w + b)
        w, b = params[-1]
        return jnp.split(seen @ w + b, 2, -1)

    def apply(self, params, seen): return self.both(params, seen)[0]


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
    odds: object = None  # odds(states): the student's odds for every move in each state

    def __repr__(self):
        return (f"right on {self.wins:.0%} of new questions" if "questions" in self.cost else f"wins {self.wins:.0%} of games") + f", taught by {self.teacher}. Cost: " + ", ".join(f"{v:,} {k}" for k, v in self.cost.items())


def _onwards(b, options, limit):
    """after(play, s, key): steps to win after every option, if `play` makes all moves from there. play: a batch of states -> moves"""
    def after(play, s, key):
        m, n = len(options), len(s["stage"])
        s, paid = b.step_and_cost({k: jnp.repeat(v, m, 0) for k, v in s.items()}, jnp.tile(options, (n,) + (1,) * (options.ndim - 1)), jax.random.split(key, n * m))

        def move(c, _):
            s, paid = c
            new, more = b.step_and_cost(s, play(s), jax.random.split(key, n * m))
            return (new, paid + more), None
        (s, paid), _ = jax.lax.scan(move, (s, paid), None, limit)
        return jnp.where(s["stage"] == b.win, paid, jnp.inf).reshape(n, m)
    return after


def _in_batches(teacher, b, options, limit, rows):
    """The known ways of a coach as compiled code. None if they branch too often for that. Then plain Python plays them."""
    try:
        plays = [b.player(w) for w in teacher.ways]
        for p in plays:
            jax.eval_shape(p, rows)
    except (RuntimeError, TypeError):
        return None
    after = _onwards(b, options, limit)
    return jax.jit(lambda s: jnp.min(jnp.stack([after(p, s, jax.random.key(0)) for p in plays]), 0))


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


GUIDES = "relax", "true", "method", "gradient", "steps"  # steps: only for a bg.rule


def teach(program, budget=None, seed=0, student=None, teacher=None, ways=(), guide="relax", losses=None, games=64, updates=None, rows=256, rate=None, cells=20_000, until=1., weight=1., verbose=False, watch=None):
    """Teach until the student wins `until` of its games twice in a row, or until `budget` moves have been simulated. Solving counts too.
    Where nobody knows the best way, go on while its wins still get shorter. Returns the best student that was seen on the way.

    guide says how much of the known method the student is held to:
        "relax"   every option is judged by the best way known so far: a solver, the author's coach, other `ways`, and the student's own. All equally good options count as right.
                  If states that look the same to the student need different moves, no option is right in all of them. Then this is "gradient". bg.report names such states.
        "true"    only the result counts. No known way is shown, the student learns from its own wins alone.
        "method"  do as the author does: one move is right. For procedures that have to be followed.
        "gradient" learn from the gradient of the student's own win value. For programs whose states can be listed. No best move is shown,
                  so it also teaches a student that sees less than the solver, for example to look before it chooses.
    ways: more known ways to win, as functions from a state to a move.
    losses: "best" and "allowed" for moves, "best" and "regret" for continuous controls. On unseen recipes the first pair taught as well as everything together, or better.
        With the gradient: "sized" takes a step of the same size in every state, "plain" follows the bare gradient.
    watch: watch(params, cost) is called before every round, and ends the training if it returns True.

    A bg.rule is taught from `budget` runs of it, 1,000 if not given. Its guides are "steps" for every decision of the program, which "relax" means here if every line can be learned that way,
    "gradient", "true" for results alone, and "method" for results and the steps the author named. `weight` is that of the gradient or the steps against the results. See calculation.py.

    A bg.check is taught too. Its ways are functions from the question to an answer. A right answer is left alone, whoever found it.
    A wrong one is pushed towards meeting the conditions, and with "relax" also towards the nearest known answer that is right."""
    if guide not in GUIDES:
        raise ValueError(f"guide is one of {', '.join(GUIDES)}")
    if is_rule(program):
        from .calculation import teach as calculate
        return calculate(program, budget or 1000, seed, student, guide, rate, updates, rows, weight, verbose)
    if guide == "steps":
        raise ValueError("guide='steps' is for a bg.rule. A game is taught move by move anyway")
    if guide == "gradient":
        if hasattr(program, "answer"):
            raise ValueError("a bg.check already teaches through its conditions. The gradient of winning is for games")
        return _by_gradient(program, teacher, budget or 1_000_000, seed, student, losses, games, updates, rate, until, cells, verbose, watch)
    asked, updates, rate = (updates, rate), updates or 20, rate or 3e-3
    if hasattr(program, "answer"):
        return _answers(program, ways, guide, budget or 1_000_000, seed, student, rows, rate, until, verbose)
    t, b = task(program), batch(program)
    b.agree(_some_states(t), t.settings())
    if guide == "true":
        teacher = None
    elif teacher is None:
        teacher = Coach(t, *ways) if ways or guide == "method" and t.coach else _pick_teacher(t, cells)
        if guide == "relax" and losses is None and isinstance(teacher, Solution) and teacher.torn():  # some states look the same to the student and need different moves
            return _by_gradient(program, teacher, budget or 1_000_000, seed, student, losses, games, *asked, until, cells, verbose, watch)
    budget = budget or (1_000_000_000 if isinstance(teacher, Tries) else 1_000_000)  # trying out needs many moves, but they are cheap
    if teacher and teacher.kind == "surrogate":
        if guide == "method":
            raise ValueError(f"{t.name} has no method to follow. Give it a coach")
        return _through_time(t, b, budget, seed, student, games, rate, until, verbose)
    moves = getattr(teacher, "moves", None) or t.settings()
    options = jnp.array([[float(v) for _, v in m.args] for m in moves]) if t.controls else jnp.arange(len(moves))
    student = student or Net(len(moves))
    losses = losses or (("best", "regret") if t.controls else ("best", "allowed"))
    told = "allowed" in losses and hasattr(student, "both") and not t.controls
    limit = t.limit or _limit(t, teacher)
    rng, key, cost = random.Random(seed), jax.random.key(seed), Counter({"moves simulated": teacher.cost if teacher else 0, "states judged": 0, "updates": 0})
    first = b.pack([t.start(rng)])
    params = student.init(key, b.see(first))
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(rate))
    held = opt.init(params)
    dice = _dice(b, first, options)
    if guide == "true" and dice:
        raise ValueError(f"{t.name} uses bg.chance, and one lucky win proves nothing. Use another guide")
    # Some teachers look at every way to win. Where one only knows some, the student's own way joins them
    own = guide == "true" or guide == "relax" and teacher is not None and not teacher.complete and not dice

    run = _player(b, student, options, limit)
    onwards = _onwards(b, options, limit)
    finish = jax.jit(lambda params, s: onwards(lambda s: options[student.apply(params, b.see(s)).argmax(1)], s, key))
    known = _in_batches(teacher, b, options, limit, first) if isinstance(teacher, Coach) and not dice else None

    def loss(params, seen, steps, may):
        scores, open_ = student.both(params, seen) if told else (student.apply(params, seen), None)
        each = sum(LOSSES[k](scores, steps) for k in losses if k in LOSSES)
        if told:
            each += optax.sigmoid_binary_cross_entropy(open_, may).mean(1)
        return each.mean(), each

    @jax.jit
    def update(params, held, *lessons):
        grad, each = jax.grad(loss, has_aux=True)(params, *lessons)
        step, held = opt.update(grad, held)
        return optax.apply_updates(params, step), held, each

    book, history, good, top, kept, since = _Book(), [], 0, (-1., 0.), params, 0
    while True:
        if watch and watch(params, cost):
            break
        starts = [t.start(rng) for _ in range(games)]
        key, k1, k2 = jax.random.split(key, 3)
        s = b.pack(starts)
        end, (_, _, paid) = run(params, s, k1, True)
        won = np.asarray(end["stage"]) == b.win
        wins, long = float(won.mean()), float(np.asarray(paid).sum(0)[won].mean()) if won.any() else 0.  # after the win nothing is paid
        history.append((cost["moves simulated"], wins))
        if verbose:
            print(f"{cost['moves simulated']:>10,} moves  {wins:.0%} won" + f" in {long:.1f} steps" * bool(won.any()), flush=True)
        good, since = good + 1 if wins >= until else 0, since + 1
        if wins > top[0] or wins == top[0] and long < .99 * top[1]:
            top, kept, since = (wins, long), params, 0
        if cost["moves simulated"] >= budget or (since >= PATIENCE and top[0] >= until if own else good == 2):
            break
        end, (seen, pick, paid) = run(params, s, k2, False)
        flat = {k: np.asarray(v).reshape(-1, *v.shape[2:]) for k, v in seen.items()}
        live = flat["stage"] < b.win
        cost["moves simulated"] += int(live.sum())
        flat = {k: v[live] for k, v in flat.items()}
        # what the student really needed from each state to the win
        needed = np.where(np.asarray(end["stage"]) == b.win, np.cumsum((np.asarray(paid) * (np.asarray(seen["stage"]) < b.win))[::-1], 0)[::-1], np.inf).reshape(-1)[live]
        pick = np.asarray(pick).reshape(-1)[live]
        if guide == "true":  # a game that was not won teaches nothing
            flat, pick, needed = {k: v[np.isfinite(needed)] for k, v in flat.items()}, pick[np.isfinite(needed)], needed[np.isfinite(needed)]
            if not len(needed):
                continue
        new = book.fresh(flat)
        if isinstance(teacher, Tries) and len(new) > 64:  # judging a state is the expensive part
            new = rng.sample(new, 64)
        if new:
            some = {k: v[new] for k, v in flat.items()}
            if guide == "true":
                steps = np.full((len(new), len(moves)), np.inf, np.float32)
            else:
                judge = teacher or _fresh(t, starts)
                before = 0 if teacher is None else judge.cost
                steps = _whole(known, some) if known else _labels(judge, b, some, moves)
                cost["moves simulated"] += int(np.where(np.isfinite(steps), steps, limit).sum()) * len(judge.ways) if known else judge.cost - before
                if guide == "method":
                    steps = _only(judge, b, some, moves, steps)
            cost["states judged"] += len(new)
            book.add(some, _whole(b.see, some), steps, _whole(b.allowed, some).astype(np.float32) if told else np.zeros((len(new), 0), np.float32))
        if own:
            better = book.lower(book.find(flat), pick, needed)
        if own and np.isfinite(needed).any():  # its own way counts once it wins
            again = np.random.default_rng(rng.getrandbits(32)).integers(0, len(book), OWN)  # and what it would need now, after every option
            far = np.asarray(finish(params, {k: jnp.asarray(v[again]) for k, v in book.rows.items()}))
            cost["moves simulated"] += int(np.where(np.isfinite(far), far, limit).sum())
            better += book.lower(np.repeat(again, len(moves)), np.tile(np.arange(len(moves)), OWN), far.reshape(-1))
            cost["lessons improved by the student"] += better
        useful = np.flatnonzero(np.isfinite(book.steps).any(1))
        if not len(useful):
            continue
        draw = np.random.default_rng(rng.getrandbits(32))
        for _ in range(updates):  # practise what is still wrong more often
            p = book.worth[useful] + .1 * book.worth[useful].mean() + 1e-6
            i = useful[draw.choice(len(p), rows, p=p / p.sum())]
            params, held, each = update(params, held, book.seen[i], book.steps[i], book.may[i])
            book.worth[i] = np.asarray(each)
            cost["updates"] += 1

    if not own:
        top, kept = (float(wins), long), params
    return Taught(top[0], *_ready(b, student, moves, kept), history, dict(cost), "its own wins" if guide == "true" else _name(teacher), _odds(b, student, kept))


def _some_states(t, n=64):
    """States from random games, to compare the compiled rules with plain Python"""
    rng, moves, found, tried = random.Random(0), t.settings(), {}, 0
    while len(found) < n and tried < 4 * n:
        s, limit = t.start(rng), rng.randint(1, 40)
        for _ in range(limit):
            tried += 1
            if s.stage in (WIN, LOSE):
                break
            found[s.key()] = s
            s = t.step(s, rng.choice(moves), rng)
    return list(found.values())[:n]


def _player(b, student, options, limit):
    """run(params, states, key, best): plays games to the end, with the best move or by the student's odds. Gives the last states and (state, move, cost) along the way."""
    @functools.partial(jax.jit, static_argnums=3)
    def run(params, s, key, best):
        def move(s, key):
            a, c = jax.random.split(key)
            scores = student.apply(params, b.see(s))
            pick = scores.argmax(1) if best else jax.random.categorical(a, scores)
            new, paid = b.step_and_cost(s, options[pick], jax.random.split(c, len(pick)))
            return new, (s, pick, paid)
        end, seen = jax.lax.scan(move, s, jax.random.split(key, limit))
        return end, seen
    return run


def _ready(b, student, moves, params):
    """(choose, params) of a student that is done"""
    score = jax.jit(lambda params, s: student.apply(params, b.see(s))[0])
    return lambda state: moves[int(score(params, b.pack([state])).argmax())], params


def _odds(b, student, params):
    f = jax.jit(lambda seen: jax.nn.log_softmax(student.apply(params, seen)))
    return lambda states: np.exp(np.asarray(f(b.see(b.pack(states))), np.float64))


ROUND, STUCK = 8, 4000  # updates for each gradient, and updates without a better win value before the training ends. More updates simulate no more moves
NEW, MIXED, REST = 16, 32, 7  # with a new world every game: games listed at a time, games in one round, and rounds before new games are listed


def _by_gradient(program, teacher, budget, seed, student, losses, games, updates, rate, until, cells, verbose, watch):
    """One round: the exact gradient for the student as it is now, then a few updates towards the odds it asks for."""
    step, = losses or ("sized",)
    if step not in ("sized", "plain"):
        raise ValueError("with the gradient, losses is ('sized',) or ('plain',)")
    rng, pool, w = random.Random(seed), teacher if isinstance(teacher, Pool) else None, None
    try:
        if pool is None:
            try:
                w = world(teacher or program, cells=cells)
            except TooLarge as e:
                if task(program).controls:
                    raise
                pool = Pool(program)
                whole = e
        if pool is not None:
            pool.more(rng, NEW)
    except TooLarge as e:
        raise TooLarge(f"no gradient: {e if pool is None or isinstance(teacher, Pool) else f'{whole}, and {e}'}. It needs a list of all states. Another guide still works") from None
    known = pool or w
    t, b, moves = known.task, batch(known.task), known.moves
    updates, rate = updates or (ROUND if step == "sized" else 1), rate or (1e-2 if step == "sized" else 3e-3)
    key, cost = jax.random.key(seed), Counter({"moves simulated": known.cost, "rounds": 0, "updates": 0, "broken gradients": 0})
    some = w or pool.draw(rng, MIXED)
    playing = np.flatnonzero(~np.asarray(some.over)).tolist()
    b.agree(some.some(random.Random(0).sample(playing, min(64, len(playing)))), moves)
    student = student or Net(len(moves))
    params = student.init(key, jnp.asarray(b.see(b.pack([t.start(random.Random(0))]))))
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(rate))
    held, limit = opt.init(params), t.limit or max(100, _limit(t, some.solution))  # a student that sees less may need more moves than the best player
    run = _player(b, student, jnp.array([[float(v) for _, v in m.args] for m in moves]) if t.controls else jnp.arange(len(moves)), limit)
    look = jax.jit(lambda params, seen: jax.nn.log_softmax(student.apply(params, seen)))

    def loss(params, seen, aim, weight):
        scores = student.apply(params, seen)
        if step == "plain":
            return -(aim * jax.nn.softmax(scores)).sum()
        return -(weight[:, None] * aim * jax.nn.log_softmax(scores)).sum()

    @jax.jit
    def update(params, held, seen, aim, weight):
        def go(c, _):
            grad = jax.grad(loss)(c[0], seen, aim, weight)
            good = functools.reduce(jnp.logical_and, (jnp.isfinite(g).all() for g in jax.tree.leaves(grad)))
            step_, new = opt.update(jax.tree.map(lambda g: jnp.where(good, g, 0), grad), c[1])
            return jax.tree.map(lambda x, y: jnp.where(good, x, y), (optax.apply_updates(c[0], step_), new), c), ~good
        return jax.lax.scan(go, (params, held), None, updates)

    def seen_by(w):
        """What the student sees: one row for each view. Rows without weight fill it up, so that there are few different sizes to compile"""
        rows, n = w.rows(w.first), len(w.first)
        full = n if pool is None else 1 << (n - 1).bit_length()
        return jnp.asarray(b.see({k: jnp.asarray(np.concatenate([v, np.repeat(v[:1], full - n, 0)])) for k, v in rows.items()}))

    history, good, best, since, near, seen = [], 0, 0., 0, None, None
    while True:
        if watch and watch(params, cost):
            break
        key, k1 = jax.random.split(key)
        end, _ = run(params, b.pack([(pool or t).start(rng) for _ in range(games)]), k1, True)  # real games, for a grid too
        wins = float((np.asarray(end["stage"]) == b.win).mean())
        history.append((cost["moves simulated"], wins))
        good, since = good + 1 if wins >= until else 0, since + 1
        if pool is not None:
            if wins > best:
                best, since = wins, 0
            if cost["rounds"] and cost["rounds"] % REST == 0 and pool.cost < budget:
                pool.more(rng, NEW)
                cost["moves simulated"] = pool.cost
            w, near, seen = pool.draw(rng, MIXED), None, None
        seen = seen_by(w) if seen is None else seen
        odds = np.exp(np.asarray(look(params, seen), np.float64))[:len(w.first)]
        odds = (odds / odds.sum(1, keepdims=True))[w.view]
        near, after, visits = w.solve(odds, near)
        value = float(w.begin @ near)
        if pool is None and value > 1.001 * best:
            best, since = value, 0
        if verbose:
            print(f"round {cost['rounds']:>4}  {cost['moves simulated']:>9,} moves  win value {value:.4g}  {wins:.0%} won", flush=True)
        if good == 2 or since * updates > (STUCK if pool is None else STUCK // 5):  # a listed world simulates nothing more, so the budget does not end it
            break
        g = w.common(near, after, visits)

        def by_view(x): return np.bincount(w.view, x, len(seen))
        if step == "plain":
            aim, weight = np.stack([by_view(visits * g[:, a]) for a in range(g.shape[1])], 1), np.zeros(len(seen))
        else:
            aim, reached = np.zeros((len(seen), len(moves))), visits * w.can
            aim[:len(w.first)] = sized(odds[w.first], g[w.first], near[w.first])
            weight = by_view(.5 * reached / max(reached.sum(), 1e-300) + .5 * w.can / max(1, w.can.sum()))
        (params, held), broken = update(params, held, seen, jnp.asarray(aim, jnp.float32), jnp.asarray(weight, jnp.float32))
        cost.update({"rounds": 1, "updates": updates, "broken gradients": int(np.asarray(broken).sum())})
    if pool is not None:
        cost.update({"games listed": len(pool.worlds), "games too large to list": pool.skipped})
    return Taught(history[-1][1] if history else 0., *_ready(b, student, moves, params), history, dict(cost), f"the gradient ({known.kind})", _odds(b, student, params))


def _answers(f, ways, guide, budget, seed, student, rows, rate, until, verbose):
    """Questions that are answered in one go. budget: how many questions are asked."""
    if guide == "method" and not ways:
        raise ValueError(f"{f.__name__} has no method to follow. Pass ways=[...]")
    parts = spread(f.kinds, f.answer)
    if odd := [k for k, _, kind in parts if not isinstance(kind, Real) or None in (kind.low, kind.high)]:
        raise TypeError(f"{odd[0]} is not a bg.Real with a range. For answers made of choices write a bg.Game, with one move per choice")
    low, high = (jnp.array([getattr(kind, e) for *_, kind in parts], jnp.float32) for e in ("low", "high"))
    rng, key = random.Random(seed), jax.random.key(seed)
    student = student or Net(len(parts))

    def ask(n):
        """n random questions for the student, and the known answers to them. Known answers that are wrong here do not count."""
        plain_ = [{k: f.kinds[k].draw(rng) for k in f.question} for _ in range(n)]
        batch = {k: jnp.asarray(np.array([f.kinds[k].code(q[k]) for q in plain_])) for k in f.question}
        known = np.array([[flat(f, way(**q)) for way in ways] for q in plain_], np.float32).reshape(n, len(ways), len(parts))
        return batch, jnp.asarray(known)

    def see(q): return jnp.concatenate([jnp.atleast_1d(_feature(v)) for k in f.question for v in _items(f.kinds[k].wrap(q[k], k))])
    def far(q, a): return _choose(every(lambda: distance(f, q | named(f, a))), lambda p: jnp.float32(p.result))
    def answer(params, seen): return (low + high) / 2 + (high - low) / 2 * jnp.tanh(student.apply(params, seen))
    see, far = jax.vmap(see), jax.vmap(far)

    def loss(params, q, known):
        a = answer(params, see(q))
        away = (((a[:, None] - known) / (high - low)) ** 2).mean(2)
        if guide == "method":
            return away[:, 0].mean()
        short = far(q, a)
        if guide == "relax" and ways:
            right = jnp.stack([far(q, known[:, i]) == 0 for i in range(len(ways))], 1)
            nearest = jnp.where(right, away, jnp.inf).min(1)
            short += jnp.where((short > 0) & jnp.isfinite(nearest), jnp.where(jnp.isfinite(nearest), nearest, 0), 0)
        return short.mean()

    @jax.jit
    def update(params, held, q, known):
        step, held = opt.update(jax.grad(loss)(params, q, known), held)
        return optax.apply_updates(params, step), held
    score = jax.jit(lambda params, q: far(q, answer(params, see(q))) == 0)
    test, _ = ask(1024)
    params = student.init(key, see(test))
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(rate))
    held, cost, history, top, kept, good = opt.init(params), Counter({"questions": 0, "updates": 0}), [], -1., params, 0
    while True:
        right = float(score(params, test).mean())
        history.append((cost["questions"], right))
        if verbose:
            print(f"{cost['questions']:>10,} questions  {right:.0%} right", flush=True)
        good = good + 1 if right >= until else 0
        if right > top:
            top, kept = right, params
        if good == 2 or cost["questions"] >= budget:
            break
        for _ in range(100):
            params, held = update(params, held, *ask(rows))
            cost += Counter({"questions": rows, "updates": 1})
    final = jax.jit(lambda q: answer(kept, see(q))[0])

    def choose(**question): return named(f, np.asarray(final({k: jnp.asarray([f.kinds[k].code(question[k])]) for k in f.question})).tolist())
    names = " and ".join(["the conditions"] * (guide != "method") + ["known answers"] * bool(ways and guide != "true"))
    return Taught(top, choose, kept, history, dict(cost), names)


def _items(v): return v if isinstance(v, list) else [v]


OWN, PATIENCE = 64, 20  # states judged by the student's own way in each round, and rounds without a shorter way before it is done


class _Book:
    """Everything that was judged so far, each state once."""
    def __init__(self):
        self.at, self.rows, self.seen, self.steps, self.may, self.worth = {}, None, None, None, None, None

    def __len__(self): return len(self.at)

    def _keys(self, flat): return [r.tobytes() for r in np.concatenate([v.reshape(len(v), -1).astype(np.float64) for v in flat.values()], 1)]

    def fresh(self, flat):
        """Positions of the states that are not in the book yet"""
        first = {}
        for i, k in enumerate(self._keys(flat)):
            if k not in self.at:
                first.setdefault(k, i)
        return list(first.values())

    def find(self, flat): return np.array([self.at.get(k, -1) for k in self._keys(flat)])

    def add(self, rows, seen, steps, may):
        n = len(self.at)
        self.at.update((k, n + i) for i, k in enumerate(self._keys(rows)))
        worth, steps = np.full(len(steps), 10.), np.array(steps, np.float32)
        if self.rows is None:
            self.rows, self.seen, self.steps, self.may, self.worth = rows, seen, steps, may, worth
        else:
            self.rows = {k: np.concatenate([v, rows[k]]) for k, v in self.rows.items()}
            self.seen, self.steps, self.may, self.worth = (np.concatenate(v) for v in ((self.seen, seen), (self.steps, steps), (self.may, may), (self.worth, worth)))

    def lower(self, at, option, steps):
        """Where the student won faster than any known way, its game is the new standard."""
        ok = (at >= 0) & np.isfinite(steps)
        at, option, steps = at[ok], option[ok], steps[ok]
        before = self.steps[at, option]
        np.minimum.at(self.steps, (at, option), steps.astype(np.float32))
        better = np.unique(np.stack([at, option], 1)[steps < before - .5], axis=0)
        self.worth[better[:, 0]] = 10.
        return len(better)


def _closest(moves, move):
    if move in moves:
        return moves.index(move)
    return min(range(len(moves)), key=lambda i: sum((float(a) - float(b)) ** 2 for (_, a), (_, b) in zip(moves[i].args, move.args)))


def _only(judge, b, rows, moves, steps):
    """The author's move as the only right one. Without an author, the first of the best."""
    out = np.full_like(steps, np.inf)
    for i, s in enumerate(b.unpack(rows)):
        if np.isfinite(steps[i]).any():
            out[i, _closest(moves, judge.move(s)) if isinstance(judge, Coach) else int(steps[i].argmin())] = 1
    return out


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
        good = functools.reduce(jnp.logical_and, (jnp.isfinite(g).all() for g in jax.tree.leaves(grad)))
        step, new = opt.update(jax.tree.map(lambda g: jnp.where(good, g, 0), grad), held)
        params, held = jax.tree.map(lambda a, b: jnp.where(good, a, b), (optax.apply_updates(params, step), new), (params, held))
        return params, held, ~good  # a broken gradient teaches nothing, and it is counted

    check = jax.jit(lambda params, s, key: run(params, s, key, 0.)[1].mean())
    cost, history, good = Counter({"moves simulated": 0, "updates": 0, "broken gradients": 0}), [], 0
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
            params, held, broken = update(params, held, b.pack([t.start(rng) if i % 2 else middle() for i in range(games)]), k1)
            cost["broken gradients"] += int(broken)
            cost["moves simulated"] += games * limit
            cost["updates"] += 1

    one = jax.jit(lambda params, s: act(params, s)[0])
    name, = t.actions
    choose = lambda state: t.move(name, **{k: min(max(float(v), kind.low), kind.high) for (k, kind), v in zip(t.controls.items(), one(params, b.pack([state])))})
    return Taught(wins, choose, params, history, dict(cost), _name(Stages(t)))
