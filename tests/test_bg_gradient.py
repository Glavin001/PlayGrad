"""Test 2 of the gradient: it is right. For games: against small changes of the student, and against games that are really played. And it teaches."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import behaviorgrad as bg
from behaviorgrad.batch import Batch, Differs
from behaviorgrad.gradient import World, sized, world
from behaviorgrad.programs.delivery import Deliver
from behaviorgrad.programs.doors import Doors
from behaviorgrad.programs.workshop import MakeTool

CLOSE = 1e-4  # 0.01%


def some_student(w, seed=0):
    """Raw outputs for every view and move, and the odds they give in every state"""
    raw = np.random.default_rng(seed).normal(size=(len(w.first), len(w.moves)))
    return raw, odds_of(w, raw)


def odds_of(w, raw):
    odds = np.exp(raw - raw.max(1, keepdims=True))
    return (odds / odds.sum(1, keepdims=True))[w.view]


def derivative(w, g):
    """visits * odds * gradient, added up over the states that look the same"""
    each = g.visits[:, None] * g.odds * g.gradient
    return np.stack([np.bincount(w.view, each[:, a], len(w.first)) for a in range(len(w.moves))], 1)


def off(w, raw, found, hair=1e-4):
    """The largest error against small changes of every raw output, as a part of the largest derivative of the same view"""
    def value(raw): return bg.gradient(w, lambda s, o=odds_of(w, raw): o[w.index(s)]).win_value
    worst = 0.
    for v in range(len(w.first)):
        if w.over[w.first[v]]:
            continue
        true = []
        for a in range(len(w.moves)):
            up, down = raw.copy(), raw.copy()
            up[v, a] += hair
            down[v, a] -= hair
            true.append((value(up) - value(down)) / (2 * hair))
        size = max(map(abs, true))
        if size > 1e-6:  # below this the small change itself is not precise enough
            worst = np.fmax(worst, np.abs(found[v] - true).max() / size) if np.isfinite(found[v]).all() else math.inf
    return worst


@pytest.mark.parametrize("program", [Deliver, Doors, MakeTool])  # with chance and stages, with states that look the same, and a larger one
def test_the_gradient_agrees_with_small_changes_of_the_student(program):
    w = world(program)
    raw, odds = some_student(w)
    if program is MakeTool:  # 106 states: change every fifth view
        keep = np.arange(len(w.first)) % 5 == 0
    g = bg.gradient(w, lambda s: odds[w.index(s)])
    found = derivative(w, g)
    if program is MakeTool:
        w2, first = w, w.first.copy()
        playing = first[keep]
        w.first = np.where(keep, first, np.flatnonzero(w.over)[0])  # the others are skipped like finished games
        assert off(w2, raw, found) < CLOSE and len(playing) > 15
        return
    assert off(w, raw, found) < CLOSE
    assert not off(w, raw, found * 1.01) < CLOSE, "a gradient that is 1% wrong has to fail"
    broken = found.copy()
    broken[0, 0] = math.nan
    assert not off(w, raw, broken) < CLOSE, "and so does a broken one"


@pytest.mark.parametrize("program", [Deliver, Doors])
def test_the_win_value_and_the_gradient_agree_with_100_000_played_games(program):
    w, n = world(program), 100_000
    raw, odds = some_student(w, 1)
    g, b = bg.gradient(w, lambda s: odds[w.index(s)]), Batch(program)
    kinds, size, code = w.task.fields, 1, {}  # a number for every state, to look its odds up
    for k, kind in kinds.items():
        code[k], size = size, size * len(kind.values())
    def number(rows): return sum(rows[k] * c for k, c in code.items()) + size * rows["stage"]
    table = np.zeros((size * (b.lose + 1), len(w.moves)), np.float32)
    table[np.asarray(number(b.pack(w.states)))] = raw[w.view]
    table = jnp.asarray(table)

    @jax.jit
    def play(rows, key):
        def move(c, key):
            (s, paid), (one, two) = c, jax.random.split(key)
            new, more = b.step_and_cost(s, jax.random.categorical(one, table[number(s)]), jax.random.split(two, len(paid)))
            return (new, paid + more), None
        return jax.lax.scan(move, (rows, jnp.zeros(len(rows["stage"]))), jax.random.split(key, 200))[0]
    begin = [w.states[i] for i in np.flatnonzero(w.begin)]
    rows = b.pack([begin[i % len(begin)] for i in range(n)])

    def played(rows, key):
        end, paid = play(rows, key)
        return np.where(np.asarray(end["stage"]) == b.win, .97 ** np.asarray(paid), 0.)
    got = played(rows, jax.random.key(0))
    assert abs(got.mean() - g.win_value) < 4 * got.std() / math.sqrt(n)
    n //= len(w.moves)  # another 100,000 games: this move first, then the student goes on
    rows = {k: v[:n] for k, v in rows.items()}
    for a, move in enumerate(w.moves):
        after, paid = b.step_and_cost(rows, jnp.full(n, a), jax.random.split(jax.random.key(1), n))
        got = .97 ** np.asarray(paid) * played(after, jax.random.key(2 + a))
        true = np.mean([g.at(s).gradient[move] for s in begin]) + g.win_value
        assert abs(got.mean() - true) < 4 * got.std() / math.sqrt(n) + 1e-7, move


def test_the_example_of_the_guide():
    t = bg.task(MakeTool)
    here = bg.gradient(MakeTool).at(t.start(trees=0, plank=2, ore=2))
    g = {str(m): round(v, 3) for m, v in here.gradient.items()}
    assert round(here.win_value, 3) == .386 and g == dict(chop=-.012, cut=-.012, burn=-.386, carve=.432, mine=-.012, build=-.012)
    assert "carve  gradient +0.4322  win value after it 0.8182" in repr(here)


def test_it_is_the_same_without_numpy():
    w, alone = world(Deliver), World(bg.solve(Deliver))
    alone.to = None
    for name in ("won", "over", "can", "begin", "view", "first"):
        setattr(alone, name, getattr(alone, name).tolist())
    a, b = bg.gradient(w), bg.gradient(alone)
    assert np.allclose(a.win_values, b.win_values, rtol=1e-9) and np.allclose(a.visits, b.visits, rtol=1e-9) and np.allclose(a.gradient, b.gradient, atol=1e-10)


def test_a_sized_step_is_the_same_for_tiny_gradients_and_lets_go_of_a_wrong_move():
    odds, g = np.full((3, 3), 1 / 3), np.array([[.3, 0, -.1], [3e-14, 0, -1e-14], [0, 0, 0]])
    target = sized(odds, g, np.array([.5, 5e-14, .5]))
    assert np.allclose(target[0], target[1]) and target[0].argmax() == 0 and np.allclose(target[2], 1 / 3)
    sure = sized(np.array([[1e-12, 1 - 1e-12]]), np.array([[.9, 0.]]), np.array([.01]))
    assert sure[0, 0] > .005


def test_what_it_cannot_do_it_says():
    class Endless(bg.Game):
        a = bg.Count()

        @bg.action
        def go(s): s.a += 1

        def goal(s): return s.a < 0
    with pytest.raises(bg.TooLarge, match="no gradient: Endless has more than 100 states"):
        bg.gradient(Endless, most=100)
    with pytest.raises(ValueError, match="They need one number for each of the 3 moves, with sum 1"):
        bg.gradient(Doors, lambda s: [.5, .5, .5])
    with pytest.raises(ValueError, match="'sized'"):
        bg.teach(Doors, guide="gradient", losses=("best",))


# Teaching

def test_the_gradient_teaches_to_look_first_and_best_moves_do_not():
    taught, told = bg.teach(Doors, guide="gradient"), bg.teach(Doors, budget=5_000)
    assert taught.wins == 1 and taught.cost["moves simulated"] == 24 and taught.cost["broken gradients"] == 0
    s = bg.task(Doors).start(side=1)
    assert [str(taught.choose(s)), str(told.choose(s))] in [["look", "go(way=0)"], ["look", "go(way=1)"]]
    assert bg.gradient(Doors, taught).win_value > .8 > .5 > bg.gradient(Doors, told).win_value


@pytest.mark.parametrize("program", [MakeTool, Deliver])
def test_it_teaches_machines_too(program):
    one, two = (bg.teach(program, guide="gradient", seed=3) for _ in range(2))
    assert one.wins == 1 and one.cost["moves simulated"] == bg.solve(program).cost
    assert all((np.asarray(a) == np.asarray(b)).all() for a, b in zip(jax.tree.leaves(one.params), jax.tree.leaves(two.params))), "same seed, same student"


def test_rules_that_compile_to_something_else_are_never_taught():
    class Odd(bg.Game):
        a = bg.Count(0, 5, start=(0, 5))
        b = bg.Count(0, 5, start=(0, 5))
        n = bg.Count(0, 3)

        @bg.action
        def go(s):
            if (s.a >= 2) is (s.b >= 2):  # `is` compares objects, not answers
                s.n += 1
            else:
                s.n = 0

        def goal(s): return s.n == 3
    with pytest.raises(Differs, match="Odd, go in play.*plain Python gives"):
        bg.teach(Odd, guide="gradient")
