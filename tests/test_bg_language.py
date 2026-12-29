"""The language: one program, run as plain Python, on numbers that remember, and as a JAX batch, always gives the same answers. Needs no JAX except where marked."""
from fractions import Fraction as Q
from itertools import product
import math
import random

import pytest

import behaviorgrad as bg
from behaviorgrad import number
from behaviorgrad.programs.addition import Adder
from behaviorgrad.programs.delivery import Deliver
from behaviorgrad.programs.jump import Cross
from behaviorgrad.programs.planning import reserve, route
from behaviorgrad.programs.recipes import Book
from behaviorgrad.programs.run_up import JustGo, RunUp
from behaviorgrad.programs.scheduling import batch_time
from behaviorgrad.programs.workshop import MakeTool

GAMES = MakeTool, Deliver, Adder, RunUp, Cross, Book
PART = dict(saw=24, forge=18, assembly=6)
RIGHT = dict(gate="both", machine="sawmill")


def visited(program, n=300, seed=0):
    t, rng = bg.task(program), random.Random(seed)
    states, s = [], t.start(rng)
    for i in range(n):
        states.append(s)
        s = t.step(s, rng.choice(t.settings(3)), rng)
        if s.stage in (bg.WIN, bg.LOSE) or i % 30 == 29:
            s = t.start(rng)
    return states


# Numbers

def test_slopes_match_the_recorded_scheduling_results():
    found = {r: bg.slope(batch_time, "rate", **PART, rate=r, **RIGHT)[:3] for r in (Q(1, 2), 1, Q(6, 5), Q(4, 3), Q(3, 2))}
    assert found == {Q(1, 2): ("smooth", -96, -96), 1: ("smooth", -24, -24), Q(6, 5): ("smooth", -Q(50, 3), -Q(50, 3)),
                     Q(4, 3): ("kink", -Q(27, 2), 0), Q(3, 2): ("smooth", 0, 0)}


def test_every_resource_sequence_has_the_right_slopes():
    """All 14,641 sequences. The need grows with every change up to the lowest point and with none after it. Where the lowest point is not unique, some slope has two sides."""
    n = unique = 0
    for x in product(range(-5, 6), repeat=4):
        total = [0]
        for c in x:
            total.append(total[-1] + c)
        low = min(total)
        n += 1
        if total.count(low) == 1:
            unique += 1
            if n % 5 == 0:
                k = total.index(low)
                assert [bg.slope(reserve, f"change[{i}]", change=list(x))[:3] for i in range(4)] == [("smooth", -(i < k), -(i < k)) for i in range(4)]
        assert reserve(list(x)) == -low
    assert (n, unique) == (14641, 12250)


def test_order_matters_for_resources():
    pairs = flips = 0
    for a, b, c, d in product(range(-5, 6), repeat=4):
        if a + b + c + d == 0 and b < c:
            pairs += 1
            flips += (reserve([a, b, c, d]) <= 3) != (reserve([a, c, b, d]) <= 3)
    assert (pairs, flips) == (415, 55)


def test_routes_and_their_kink():
    for i in range(41):
        for closed in (False, True):
            d = Q(i, 8)
            assert route(d, closed) == (7 if closed else min(5 + d, 7))
            s = bg.slope(route, "delay", delay=d, closed=closed)
            assert s[:3] == (("smooth", 0, 0) if closed or d > 2 else ("kink", 1, 0) if d == 2 else ("smooth", 1, 1))


@pytest.mark.parametrize("f, x", [(bg.sin, .7), (bg.cos, .7), (bg.exp, .3), (bg.log, 2.), (bg.sqrt, 2.), (bg.tanh, .4), (lambda x: x ** 3 / (1 + x), 1.5),
                                  (lambda x: abs(x - 2) * x, 1.5), (lambda x: max(x, 1) * min(x, 4), 2.), (lambda x: 7.5 % x + 7.5 // x, 2.2)])
def test_slopes_match_finite_differences(f, x):
    def g(x: bg.Real(0, 5)): return f(x)
    s, h = bg.slope(bg.rule(g), "x", x=x), 1e-6
    assert s.kind == "smooth" and s.left == pytest.approx((f(x + h) - f(x - h)) / 2 / h, rel=1e-5)


def test_a_hard_goal_is_a_jump_that_still_knows_the_distance():
    @bg.rule
    def landed(x: bg.Real(0, 20)): return 1 if 9 <= x <= 11 else 0
    assert [bg.slope(landed, "x", x=x).kind for x in (8, 9, 10, 11)] == ["smooth", "jump", "smooth", "jump"]

    class Land(bg.Game):
        x = bg.Real(0, 20, start=0.)
        @bg.action
        def move(s, by: bg.Real(-1, 1)): s.x += by
        def goal(s): return 9 <= s.x <= 11
    t = bg.task(Land)
    d = [t.exits(t.start(x=x)).get("WIN")[0] * 20 for x in (0., 6., 9.5, 12., 18.)]
    assert d == pytest.approx([9, 3, 0, 1, 7])


def test_opaque_code_is_measured_from_outside():
    engine = bg.opaque(lambda x: math.sin(x) ** 2)
    @bg.rule
    def f(x: bg.Real(0, 5)): return engine(x) + x
    s = bg.slope(f, "x", x=1.)
    assert s.source == "estimated" and s.left == pytest.approx(math.sin(2) + 1, abs=1e-3)
    assert bg.trace(f, x=1.).blind


def test_numbers_refuse_to_forget():
    @bg.rule
    def f(x: bg.Real(0, 5)): return math.sin(x)
    with pytest.raises(TypeError, match="bg.sin"):
        bg.trace(f, x=1.)


def test_a_trace_tells_what_decided():
    t = bg.trace(batch_time, **PART, rate=1, **RIGHT)
    assert (t.value, dict(t.steps), t.limits, t.formula) == (30, dict(planks=24, bolts=18, start=24), [("sawmill", 6)], "max(saw / rate, forge) + assembly")


def test_every_way_through_an_if_is_found():
    def run(x):
        def f():
            if x > 3 and x < 5 or x == 9: return "yes"
            return "no"
        return number.every(f)
    for v in range(12):
        ways = run(number.Num(v, whole=True, tree="x"))
        for result in ("yes", "no"):
            far = number.nearest([p for p in ways if p.result == result])
            assert far == min(abs(v - w) for w in range(-20, 30) if (w == 4 or w == 9) == (result == "yes"))


# Programs

@pytest.mark.parametrize("program", GAMES)
def test_numbers_that_remember_do_not_change_the_game(program):
    """Whether a move is allowed, and where the machine goes, is the same as in plain Python."""
    t = bg.task(program)
    for s in visited(program, 150):
        for m in t.settings(3):
            ok, ways = t.outcomes(s, m)
            assert t.allowed(s, m)[0] == ok
        if s.stage not in (bg.WIN, bg.LOSE):
            here = t._advance(s.copy())
            assert [to for to, (far, gaps) in t.exits(s).items() if not gaps] == [here]


def test_a_step_leaves_the_old_state_alone():
    for program in GAMES:
        t = bg.task(program)
        for s in visited(program, 50):
            key = s.key()
            for m in t.settings(3):
                t.outcomes(s, m)
            assert s.key() == key


def test_missing_parts_are_named():
    t = bg.task(MakeTool)
    ok, gaps = t.allowed(t.start(plank=1), t.move("carve"))
    assert not ok and [str(g) for g in gaps] == ["plank >= 2, off by 1"]
    assert [str(g) for g in t.exits(t.start(ore=1))["build"][1]] == ["handle >= 1, off by 1", "ore >= 2, off by 1"]
    t = bg.task(Deliver)
    assert [str(g) for g in t.allowed(t.start(place="store", bolt=1), t.move("join"))[1]] == ["place == 'bench'", "board"]


def test_every_later_stage_is_ahead_of_every_earlier_one():
    for program in (MakeTool, Deliver, RunUp):
        t = bg.task(program)
        ahead = {}
        for s in visited(program, 600):
            ahead.setdefault(s.stage, []).append(t.ahead(s))
        order = [k for k in (*t.stages, bg.WIN) if k in ahead]
        assert len(order) > 1
        for a, b in zip(order, order[1:]):
            assert min(ahead[a]) >= max(ahead[b])


def broken(**parts):
    return type("Broken", (MakeTool,), parts)


@pytest.mark.parametrize("parts, message", [
    (dict(prepare=lambda s: "build" if s.handel else None), "Did you mean 'handle'"),
    (dict(prepare=lambda s: "biuld" if s.handle else None), "Did you mean 'build'"),
    (dict(prepare=lambda s: setattr(s, "handle", 1)), "only actions change it"),
    (dict(game=None), "game = "),
])
def test_mistakes_get_a_helpful_message(parts, message):
    with pytest.raises((AttributeError, ValueError, TypeError), match=message):
        bg.task(broken(**parts))


def test_the_world_cannot_read_the_task():
    class Cheat(bg.Game):
        x = bg.Count()
        @bg.action
        def go(s): s.x += s.stage == "play"
    with pytest.raises(TypeError, match="must not depend on the task"):
        bg.task(Cheat)


# The same program in JAX

@pytest.mark.parametrize("program", GAMES)
def test_a_batch_equals_plain_python(program):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import numpy as np
    t, b = bg.task(program), bg.Batch(program)
    states = [s for s in visited(program, 200)]
    rows = b.pack(states)
    if not t.controls:
        assert b.unpack(rows) == states
        assert np.array_equal(b.allowed(rows), [[t.allowed(s, m)[0] for m in t.moves] for s in states])
    assert np.asarray(b.ahead(rows)) == pytest.approx([t.ahead(s) for s in states], abs=1e-4)
    keys = jax.random.split(jax.random.key(0), len(states))
    for i, m in list(enumerate(t.settings(3)))[::3]:
        move = jnp.array([[float(v) for _, v in m.args]] * len(states)) if t.controls else jnp.full(len(states), i)
        for old, new in zip(states, b.unpack(b.step(rows, move, keys))):
            ways = [s for _, _, s in t.outcomes(old, m)[1]]
            assert any(new.stage == w.stage and all(x == pytest.approx(y, abs=1e-4) for x, y in zip(new.dict().values(), w.dict().values())) for w in ways), (old, m, new, ways)


def test_a_batch_throws_the_same_dice_as_the_rules_say():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    t, b, n = bg.task(Deliver), bg.Batch(Deliver), 20_000
    s = t.start(place="store", bolt=1)
    new = b.step(b.pack([s] * n), jnp.full(n, t.moves.index(t.move("go", to="bench"))), jax.random.split(jax.random.key(1), n))
    assert float(new["bolt"].mean()) == pytest.approx(.9, abs=.01)
    with pytest.raises(RuntimeError, match="random key"):
        b.step(b.pack([s]), jnp.zeros(1, int), None)


def test_a_slope_through_a_batch_is_the_slope_of_the_rules():
    """Differentiating the JAX batch agrees with the slope of the same step in plain Python."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    t, b = bg.task(JustGo), bg.Batch(JustGo)
    s = t.start(x=-.9, v=.3)
    rows = b.pack([s])
    slope = jax.grad(lambda u: b.ahead(b.step(rows, jnp.array([[u]]), None))[0])(.2)
    h = 1e-4
    near = [t.ahead(t.step(s, t.move("push", force=.2 + d))) for d in (-h, h)]
    assert float(slope) == pytest.approx((near[1] - near[0]) / 2 / h, rel=1e-3)


def test_first_values_can_depend_on_each_other():
    """Every recipe book starts with enough raw material, and without the spare piece one less is not enough."""
    t, rng, short = bg.task(Book), random.Random(0), 0
    for _ in range(40):
        s = t.start(rng, length=rng.randint(2, 3))
        assert bg.solve(t, [s]).steps(s) < math.inf
        if not s.spare:
            less = s.copy()
            less.have[0] -= 1
            short += bg.solve(t, [less]).steps(less) == math.inf
    assert short > 5
