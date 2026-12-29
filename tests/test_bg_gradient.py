"""Test 2 of the gradient: it is right. For games: against small changes of the student, and against games that are really played.
For calculations: against small changes of every input, calculated with fractions. And it teaches."""
from fractions import Fraction
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import behaviorgrad as bg
from behaviorgrad.batch import Batch, Differs
from behaviorgrad.blocks import BLOCKS
from behaviorgrad.calculation import Rule
from behaviorgrad.learn import Net
from behaviorgrad.gradient import Pool, World, sized, world
from behaviorgrad.grid import GridWorld
from behaviorgrad.number import plain
from behaviorgrad.programs.delivery import Deliver
from behaviorgrad.programs.doors import Doors
from behaviorgrad.programs.product import product
from behaviorgrad.programs.recipes import Book
from behaviorgrad.programs.roads import trip
from behaviorgrad.programs.run_up import JustGo
from behaviorgrad.programs.scheduling import batch_time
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
    taught, told = bg.teach(Doors, guide="gradient"), bg.teach(Doors, teacher=bg.Solution(Doors), budget=5_000)
    assert taught.wins == 1 and taught.cost["moves simulated"] == 24 and taught.cost["broken gradients"] == 0
    s = bg.task(Doors).start(side=1)
    assert [str(taught.choose(s)), str(told.choose(s))] in [["look", "go(way=0)"], ["look", "go(way=1)"]]
    assert bg.gradient(Doors, taught).win_value > .8 > .5 > bg.gradient(Doors, told).win_value


@pytest.mark.parametrize("program", [MakeTool, Deliver])
def test_it_teaches_machines_too(program):
    one, two = (bg.teach(program, guide="gradient", seed=3) for _ in range(2))
    assert one.wins == 1 and one.cost["moves simulated"] == bg.solve(program).cost
    assert all((np.asarray(a) == np.asarray(b)).all() for a, b in zip(jax.tree.leaves(one.params), jax.tree.leaves(two.params))), "same seed, same student"


def test_a_small_budget_does_not_return_an_untrained_student():
    """All moves go into the list of states. After that more training costs none."""
    taught = bg.teach(MakeTool, guide="gradient", budget=10)
    assert taught.wins == 1 and taught.cost["moves simulated"] == 558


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


def test_a_win_value_of_almost_nothing_is_enough():
    """24 right moves in a row, and a wrong one starts again. Random play would need billions of games for one win."""
    class Lock(bg.Game):
        at = bg.Count(0, 24)

        @bg.action
        def turn(s, way: bg.Count(0, 3)):
            if way == s.at * 7 % 4: s.at += 1
            else: s.at = 0
        def goal(s): return s.at == 24
        def see(s): return [bg.where(s.at == i, 1, 0) for i in range(24)]
    assert bg.gradient(Lock).win_value < 1e-12
    assert bg.teach(Lock, guide="gradient").wins == 1


# Worlds that cannot be listed as a whole

@pytest.fixture(scope="module")
def cart(): return GridWorld(JustGo)


def test_a_move_on_the_grid_leads_somewhere_with_the_whole_weight(cart):
    paid = np.asarray(cart.to.sum(1)).reshape(-1, len(cart.moves))[~cart.over]
    assert np.allclose(paid, .97) and cart.begin.sum() == pytest.approx(1) and cart.kind == "estimated"
    for i in (0, 77, 5000, len(cart.over) - 1, len(cart.over) - 2):
        assert cart.index(cart.some([i])[0]) == i


def test_the_gradient_on_a_grid_teaches_to_back_away_first(cart):
    """No stage says so, and an untrained student almost never wins. What counts are real games, not the grid."""
    g = bg.gradient(cart)
    assert 1e-6 < g.win_value < 1e-3 and "estimated" in repr(g) and "e-05" in repr(g)
    taught = bg.teach(JustGo, guide="gradient", teacher=cart)
    assert taught.wins == 1 and taught.teacher == "the gradient (estimated)" and taught.cost["updates"] <= 200
    state, path = bg.task(JustGo).start(), []
    while state.stage == "charge" and len(path) < 40:
        state = bg.task(JustGo).step(state, taught.choose(state))
        path.append(state.x)
    assert state.stage == bg.WIN and min(path) < -.8
    # How good is the estimate? The same student in 4,000 real games, with chance only in its own moves
    b, sets = bg.Batch(JustGo), jnp.array([[float(v) for _, v in m.args] for m in cart.moves])
    odds = lambda s: jnp.log(jnp.asarray(near.odds, jnp.float32))[jnp.ravel_multi_index(nearest(s), cart.solution.worth.shape, mode="clip")]
    near = bg.gradient(cart, taught)

    def nearest(s):
        _, low, part = cart.solution._nodes(s)
        return (jnp.zeros_like(low[0]), *(i + (p >= .5) for i, p in zip(low, part)))

    def move(s, key): new = b.step(s, sets[jax.random.categorical(key, odds(s))], None); return new, new["stage"] == b.win
    won = np.asarray(jax.lax.scan(move, b.pack([bg.task(JustGo).start()] * 4000), jax.random.split(jax.random.key(0), 300))[1])
    real = np.where(won.any(0), .97 ** (won.argmax(0) + 1), 0).mean()
    assert abs(real - near.win_value) < .1 * real


def test_a_new_world_every_game_is_listed_from_its_own_start():
    import random
    rng, t = random.Random(0), bg.task(Book)
    pool = Pool(Book)
    pool.more(rng, 3)
    both = World.join(pool.worlds)
    values = [bg.gradient(w).win_value for w in pool.worlds]
    joined = bg.gradient(both)
    assert joined.win_value == pytest.approx(sum(values) / 3) and len(both.states) == sum(len(w.states) for w in pool.worlds)
    alone, n = bg.gradient(pool.worlds[0]), len(pool.worlds[0].states)
    assert np.allclose(joined.gradient[:n], alone.gradient) and np.allclose(joined.visits[:n], alone.visits / 3)
    start = t.start(rng, length=2)
    assert bg.gradient(Book, starts=[start]).at(start).state == start
    small = Pool(Book, most=20)
    small.more(rng, 10)
    assert small.skipped and small.skipped + len(small.worlds) == 10
    with pytest.raises(bg.TooLarge, match="more than 3 states, even from one start"):
        Pool(Book, most=3).more(rng, 2)


def test_teaching_with_a_new_world_every_game():
    rounds = []
    taught = bg.teach(Book, guide="gradient", budget=12_000, watch=lambda params, cost: rounds.append(cost["moves simulated"]) or cost["rounds"] >= 20)
    assert taught.cost["games listed"] >= 32 and taught.cost["rounds"] == 20 and rounds[0] < rounds[-1] == taught.cost["moves simulated"]
    assert max(w for _, w in taught.history) > taught.history[0][1]


def test_what_cannot_be_listed_says_why():
    class Wide(bg.Game):
        x = bg.Real(start=0.)

        @bg.action
        def push(s, force: bg.Real(-1, 1)): s.x += force
        def goal(s): return s.x > 5
    for ask in (bg.gradient, lambda p: bg.teach(p, guide="gradient")):
        with pytest.raises(bg.TooLarge, match="no gradient.*continuous controls.*x has no range"):
            ask(Wide)


# Calculations

def whole_numbers(f):
    """The same rule for whole numbers in place of real ones"""
    def turned(kind): return bg.Many(turned(kind.kind), kind.n) if isinstance(kind, bg.Many) else bg.Count(int(kind.low), int(kind.high)) if isinstance(kind, bg.Real) else kind
    g = lambda **named: f(**named)
    g.__name__, g.kinds, g.hidden, g.seen = f.__name__, {k: turned(v) for k, v in f.kinds.items()}, [], list(f.kinds)
    return g


def by_small_change(r, row, known):
    """The derivative for every number of a row, with exact fractions, from both sides. None where there is no derivative"""
    hair, out = Fraction(1, 10 ** 6), []
    exact = [int(v) if jump and not k else Fraction(v) for v, jump, k in zip(row.tolist(), r.jumps, known)]

    def value(numbers):
        named = {}
        for v, (k, at, kind) in zip(numbers, r.parts):
            v = kind.options[v] if isinstance(kind, bg.Choice) else v
            named[k] = v if at is None else named.get(k, []) + [v]
        return plain(r.f(**named))
    for i, k in enumerate(known):
        if not k:
            out.append(None)
            continue
        low, here, high = (value([v + d if j == i else v for j, v in enumerate(exact)]) if d else value(exact) for d in (-hair, 0, hair))
        out.append((float((here - low) / hair), float((high - here) / hair)))
    return out


def wrong(r, x, slope, known):
    """Where the backward pass is not the derivative: (kind of place, input, found, from the left, from the right)"""
    found = []
    for row, s, ok in zip(x, slope, known):
        for name, v, k, sides in zip(r.names, s, ok, by_small_change(r, row, ok)):
            if k:
                (left, right), close = sides, CLOSE * max(1, *map(abs, sides))
                smooth = abs(left - right) <= close
                if not (min(sides) - close <= v <= max(sides) + close) and (smooth or max(map(abs, sides)) < 1e4):  # above that the result itself jumps
                    found.append(("smooth" if smooth else "tie", name, float(v), left, right))
    return found


@pytest.mark.parametrize("name", BLOCKS)
def test_the_backward_pass_is_the_derivative_of_every_block(name):
    b = BLOCKS[name]
    for f in (b.f, whole_numbers(b.f)):
        r = Rule(f)
        x = r.draw(np.random.default_rng(0), 64)
        _, slope, known, _ = r.all(x)
        assert not wrong(r, x, slope, known)
        real, whole = known[:, ~r.jumps], known[:, r.jumps]
        assert real.all() and np.isfinite(slope[known]).all()
        if f is not b.f:
            assert whole.all() if b.whole == "the same" else not whole.all()
        if (rows := slope[known & (np.abs(slope) > .1)]).size:  # what must fail: 1% off, or broken
            assert wrong(r, x, slope * 1.01, known), rows
            assert wrong(r, x, slope * math.nan, known)


def test_a_tie_gives_a_slope_between_the_two_sides():
    s = bg.gradient(trip, SA=2, SB=5, AB=3, AT=6, BT=3)  # S-B is as long as S-A-B, and S-A-T as both
    assert s.value == 8 and s["SB"] == s["AB"] == .25 and s["BT"] == .5 and s["AT"] == .5 and s["SA"] == .75
    for k in trip.kinds:
        sides = bg.slope(trip, k, SA=2, SB=5, AB=3, AT=6, BT=3)
        assert sides.right <= s[k] <= sides.left


def test_the_shortest_way_is_in_the_gradient():
    assert dict(bg.gradient(trip, SA=2, SB=6, AB=1, AT=7, BT=3)) == dict(SA=1, SB=0, AB=1, AT=0, BT=1)


def test_no_derivative_is_said_with_its_line():
    s = bg.gradient(BLOCKS["lookup"].f, xs=[1., 2., 3.], a=7)
    assert s["xs"] == [0, 1, 0] and s["a"] is None and "a % 3" in s.why["a"]
    s = bg.gradient(BLOCKS["choice"].f, how="add", x=1., y=2.)
    assert s["how"] is None and s.why["how"] == "how is a choice" and s["x"] == s["y"] == 1


def test_a_branch_that_is_not_taken_cannot_break_the_gradient():
    real = bg.Real(-2, 2)

    @bg.rule
    def careful(a: real, b: real):
        part = a / b if b != 0 else a
        return part + bg.sqrt(a) if a > 0 else part
    assert dict(bg.gradient(careful, a=-1., b=0.)) == dict(a=1, b=0) and dict(bg.gradient(careful, a=0., b=2.)) == dict(a=.5, b=0)
    assert dict(bg.gradient(careful, a=1., b=2.)) == dict(a=1, b=-.25)

    @bg.rule
    def broken(a: real): return bg.sqrt(bg.abs(a))
    r = Rule(broken)
    assert not np.isfinite(r.all(np.zeros((1, 1), np.float32))[1]).all()  # here there is none, and bg.teach leaves the run out and counts it


def test_what_the_gradient_leaves_out_is_what_jumps():
    """a // b: the slope is 0 for a and b nearly everywhere. A step at 0 of height h among inputs from -9 to 9 can be calculated by hand."""
    real = bg.Real(-9, 9)

    @bg.rule
    def step(x: real): return x + (5 if x > 0 else 0)

    @bg.rule
    def stairs(x: real): return 4 if x > 0 else 0

    @bg.rule
    def rest(x: bg.Real(0, 9)): return x % 2
    assert Rule(product).left_out < .001 and Rule(trip).left_out < .01  # it bends, but it does not jump
    assert Rule(stairs).left_out == pytest.approx(1) and .2 < Rule(step).left_out < .5
    assert Rule(rest).left_out > 2  # the slope is always 1, but x % 2 never gets above 2
    own = Net(1)  # a student of your own is not taught in steps
    assert "results" == bg.teach(rest, 50, updates=100, student=own).teacher and "results and the gradient" == bg.teach(step, 50, updates=100, student=own).teacher
    assert "results and the gradient" == bg.teach(rest, 50, updates=100, guide="gradient").teacher
    assert any("jumps against its slope" in p for p in bg.report(rest)["problems"]) and bg.report(step)["problems"] == bg.report(trip)["problems"] == []


def test_the_gradient_teaches_a_calculation_with_fewer_runs():
    few, more = (bg.teach(trip, 50, guide=g, updates=1500) for g in ("true", "gradient"))
    assert more.error < .5 * few.error and more.cost["runs of the program"] == 50
    assert abs(more.answer(SA=2, SB=6, AB=1, AT=7, BT=3) - 6) < 1.5
    assert bg.teach(trip, 50, guide="method", updates=100).teacher == "results and the author's steps"
    with pytest.raises(ValueError, match="no steps to follow"):
        bg.teach(product, 50, guide="method")
    with pytest.raises(TypeError, match="gate, machine"):
        bg.teach(batch_time)
