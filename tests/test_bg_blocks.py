"""Test 1 of the gradient: a program gives the same result in plain Python and compiled. For every building block, every pair of them and 1,000 random programs."""
import inspect
import operator
import random

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import behaviorgrad as bg
from behaviorgrad.batch import Batch, _choose, _type
from behaviorgrad.blocks import BLOCKS, above, choice, digit, digits, flag, page, real, row, word
from behaviorgrad.number import INSTEAD, Fact, Num, every, plain

ROWS, CLOSE = 64, 1e-5  # inputs per program. Whole numbers have to be equal, real ones up to 0.001% of their size (at least of 1)
INPUTS = dict(x=real, y=above, z=real, a=digit, b=digit, f=flag, g=flag, xs=row, ds=digits, how=word)


def draw(kinds, seed):
    rng = random.Random(seed)
    return [{k: v.draw(rng) for k, v in kinds.items()} for _ in range(ROWS)]


def columns(kinds, inputs, real_type):
    return {k: np.array([v.code(i[k]) for i in inputs], real_type if _type(v) is np.float32 else np.int32) for k, v in kinds.items()}


def ways(program, kinds, columns, most=512):
    """Every way through the program, on all inputs at once"""
    named = {k: v.wrap([c for c in columns[k].T] if isinstance(v, bg.Many) else columns[k], k) for k, v in kinds.items()}
    return every(lambda: program(**named), most=most)


def compiled(program, kinds, inputs, real_type):
    """The program run once on all inputs by JAX"""
    def run(c): return _choose(ways(program, kinds, c), lambda p: jnp.broadcast_to(jnp.asarray(plain(p.result), real_type), ROWS))
    return np.asarray(jax.jit(run)(columns(kinds, inputs, real_type)))


def differs(program, kinds, inputs, real_type=np.float32):
    """The inputs where the two ways disagree"""
    alone = [plain(program(**i)) for i in inputs]
    both = compiled(program, kinds, inputs, real_type)
    return [(i, a, float(b)) for i, a, b in zip(inputs, alone, both) if not (float(a) == b if isinstance(a, int) else abs(a - b) <= CLOSE * max(1, abs(a)))]


# Programs made of blocks

def whole(v): return isinstance(v, (int, Fact)) or isinstance(v, Num) and v.whole


def fit(kind, v, more=None):
    """Any number as something a block can take. Real ones are moved a little off the round numbers: compiled, x / 9 may differ in the last bit,
    and that would decide a comparison between two numbers that are exactly equal."""
    if isinstance(v, (list, str, bg.number.Pick)):
        return v
    if isinstance(kind, bg.Many):
        return [fit(kind.kind, v), *(more or [2] * kind.n)[1:]]
    if isinstance(kind, bg.Flag):
        return v >= 4
    if isinstance(kind, bg.Choice):
        return "add" if v >= 4 else "take" if v >= 0 else "larger"
    if isinstance(kind, bg.Count):
        return v % 10 if whole(v) else (v >= 1) + 2 * (v >= 3) + 3 * (v >= -2) + 3 * (v >= -5)
    v = .9173 * bg.min(9, bg.max(-9, v)) + .0173
    return v if kind is real else 1 + bg.abs(v) * .8


def after(first, second):
    """second, with the result of first in place of its first input"""
    f, g = first.f, second.f
    into = list(g.kinds)[0]
    kinds = {f"one_{k}": v for k, v in f.kinds.items()} | {f"two_{k}": v for k, v in g.kinds.items()}

    def program(**named):
        one, two = ({k[4:]: v for k, v in named.items() if k[:4] == part} for part in ("one_", "two_"))
        return g(**two | {into: fit(g.kinds[into], f(**one), two[into] if isinstance(two[into], list) else None)})
    return program, kinds


def some_program(seed):
    """3 to 6 blocks, plain, behind an `if` or in a loop. Each takes its inputs from the program's inputs or from any earlier result."""
    rng = random.Random(seed)
    lines = []
    for _ in range(rng.randint(3, 6)):
        how, picked = rng.choice(["once", "once", "if", "loop"]), rng.choices(list(BLOCKS.values()), k=2)
        lines.append((how, [(b.f, {k: rng.random() for k in b.f.kinds}) for b in picked], rng.random()))

    def program(**named):
        done = [v for v in named.values() if isinstance(v, (int, float, Num, Fact))]

        def call(f, wires):
            args = {}
            for k, kind in f.kinds.items():
                v = done[int(wires[k] * len(done))]
                args[k] = fit(kind, v, named["ds" if kind is digits else "xs"] if isinstance(kind, bg.Many) else None)
            return f(**args)
        for how, (one, two), at in lines:
            if how == "if":
                asked = done[int(at * len(done))]
                done.append(call(*one) if asked >= 3 else call(*two))
            else:
                for _ in range(1 + (how == "loop")):
                    done.append(call(*one))
        return done[-1] + done[-2] / 2
    return program


# The tests

@pytest.mark.parametrize("name", BLOCKS)
def test_a_block_gives_the_same_result_in_plain_python_and_compiled(name):
    f = BLOCKS[name].f
    assert not differs(f, f.kinds, draw(f.kinds, 0))


@pytest.mark.parametrize("name", BLOCKS)
def test_so_does_every_pair_that_starts_with_it(name):
    with jax.enable_x64(True):
        for i, second in enumerate(BLOCKS.values()):
            program, kinds = after(BLOCKS[name], second)
            wrong = differs(program, kinds, draw(kinds, i), np.float64)
            assert not wrong, f"{name}, then {second.name}: {len(wrong)} of {ROWS} inputs differ, for example {wrong[0]}"


@pytest.mark.parametrize("part", range(10))
def test_and_a_thousand_random_programs(part):
    seed, tested, too_long = 1_000_000 * part, 0, 0
    with jax.enable_x64(True):
        while tested < 100:
            seed += 1
            program, inputs = some_program(seed), draw(INPUTS, seed)
            try:  # the library allows 512 ways through a program. Shorter ones save time here, and NumPy tells quickly which they are
                ways(program, INPUTS, columns(INPUTS, inputs, np.float64), most=24)
            except RuntimeError as e:
                assert "more than 24 ways through this code" in str(e)
                too_long += 1
                continue
            wrong = differs(program, INPUTS, inputs, np.float64)
            assert not wrong, f"program {seed}: {len(wrong)} of {ROWS} inputs differ, for example {wrong[0]}"
            tested += 1
    assert too_long < 200


def test_a_wrong_block_is_noticed():
    """The mistake this test was written for: two comparisons that were compared as objects and not as answers"""
    def bad(x, y): return x if ((x >= 2) is (y >= 2)) else y
    assert len(differs(bad, dict(x=real, y=above), draw(dict(x=real, y=above), 0))) > 10


class Everything(bg.Game):
    x = bg.Real(-9, 9)
    y = bg.Real(1, 9)
    a = bg.Count(0, 9)
    b = bg.Count(0, 9)
    f = bg.Flag()
    xs = bg.Many(bg.Real(-9, 9), 3)
    how = bg.Choice("add", "take", "larger")
    out = bg.Real(-9999, 9999, start=0.)

    @bg.action
    def use(s, block: bg.Choice(*(b for b in BLOCKS if not {"g", "ds"} & set(BLOCKS[b].f.kinds)))):
        f = BLOCKS[block].f
        s.out = f(**{k: fit(v, getattr(s, k), s.xs) for k, v in f.kinds.items()})

    @bg.action
    def write(s, at: bg.Count(0, 2)):
        bg.need((s.a >= 5) != (s.b >= 5))
        s.xs[(s.a + at) % 3] = s.xs[s.b % 3] + 1
        s.f = s.f ^ (s.a == s.b)
        s.a = (s.a + 1) % 10


class InStages(bg.Machine):
    game = Everything

    def low(s):
        if (s.out >= 3) == (s.a >= 5):
            return "high"

    def high(s):
        if s.xs[s.a % 3] >= 5:
            return bg.WIN
        if s.f and s.b == 0:
            return bg.LOSE


def test_every_block_in_a_game_with_needs_and_stages():
    t, b = bg.task(InStages), Batch(InStages)
    rng = random.Random(3)
    states = []
    for _ in range(ROWS):
        s = t.start(rng)
        s.f, s._stage = rng.randint(0, 1), rng.choice(t.stages)
        s.a, s.b = rng.randint(0, 9), rng.choice([0, rng.randint(0, 9)])
        states.append(s)
    after = jax.jit(lambda s, k: b.all_steps(s, k))(b.pack(states), jax.random.split(jax.random.key(0), ROWS))
    ends = set()
    for move, (batch, _) in zip(t.moves, after):
        for s, both in zip(states, b.unpack(batch)):
            alone = t.step(s, move)
            ends.add(alone.stage)
            for k, v in alone.dict().items():
                w = getattr(both, k)
                assert w == v if isinstance(v, (int, str)) else np.allclose(w, v, rtol=CLOSE, atol=CLOSE), (str(move), k, s, v, w)
            assert both.stage == alone.stage, (str(move), s, alone)
    assert ends == {"low", "high", bg.WIN, bg.LOSE}


# What is not a block

def test_every_operator_is_a_block_or_an_error_that_names_the_line():
    x, y = Num(3, 0, (0, 9), True, "x"), Num(2, 0, (0, 9), True, "y")
    signs = ["add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "ge", "gt", "le", "lt", "eq", "ne", "lshift", "rshift", "matmul"]
    for name in signs:
        f = getattr(operator, name)
        if name in INSTEAD:
            for a, b in ((x, y), (x, 2), (2, x), (x >= 2, 2)):
                with pytest.raises(TypeError, match=r"Write .* \(test_bg_blocks.py:\d+\)"):
                    f(a, b)
        else:
            assert plain(f(x, y)) == f(3, 2)
    with pytest.raises(TypeError, match=r"test_bg_blocks.py:\d+"):
        ~x
    with pytest.raises(TypeError, match=r"`&` only works between comparisons and flags here \(test_bg_blocks.py:\d+\)"):
        x & y
    with pytest.raises(TypeError, match=r"bg.sqrt.*test_bg_blocks.py:\d+"):
        import math
        math.sqrt(x)


def line_of(f, text): return inspect.getsourcelines(f)[1] + next(i for i, code in enumerate(inspect.getsource(f).split("\n")) if text in code)


def test_a_loop_that_only_the_state_ends_is_refused_with_its_line():
    class Endless(bg.Game):
        a = bg.Count(0, 9)
        b = bg.Count(0, 9)

        @bg.action
        def go(s):
            while s.a < 9:
                s.a += s.b

        def goal(s): return s.a >= 9
    b = Batch(Endless)
    with pytest.raises(RuntimeError, match=f"test_bg_blocks.py:{line_of(Endless.go, 'while')} is still asking after 512 questions"):
        b.step(b.pack([b.task.start(b=1)]), jnp.zeros(1, int), None)


def test_a_position_has_to_be_a_whole_number_with_a_range():
    for kind, why in ((bg.Real(0, 2), "is not a whole number"), (bg.Count(0), "its range is not known")):
        class Wrong(bg.Game):
            a = kind
            out = bg.Count(0, 9)

            @bg.action
            def go(s): s.out = [1, 2, 3][s.a]

            def goal(s): return s.out == 3
        b = Batch(Wrong)
        with pytest.raises(TypeError, match=why + r".*test_bg_blocks.py:\d+"):
            b.step(b.pack([b.task.start()]), jnp.zeros(1, int), None)


# Slopes that do not exist, and what an answer still lacks

def test_a_whole_number_has_no_slope_through_a_step():
    count, number = bg.Count(0, 9), bg.Real(0, 9)

    @bg.rule
    def rest(a: count, b: count): return (a + b) % 5

    @bg.rule
    def rest_of_reals(a: number, b: number): return (a + b) % 5

    @bg.rule
    def read(at: count, x: number): return [x, 2 * x, 3 * x][at]

    @bg.rule
    def far(a: count): return 9 if a >= 5 else 0
    s = bg.slope(rest, "a", a=2, b=2)
    assert (s.kind, s.left, s.right) == ("none", None, None) and s.source.startswith("(a + b) % 5 in test_bg_blocks.py:")
    assert bg.slope(rest_of_reals, "a", a=2, b=2)[:3] == ("smooth", 1, 1)
    assert bg.slope(read, "at", at=1, x=2).kind == "none" and bg.slope(read, "x", at=1, x=2)[:3] == ("smooth", 2, 2)
    assert bg.slope(far, "a", a=3)[:3] == ("smooth", 0, 0)


def test_two_answers_know_how_far_they_are_from_being_equal():
    x, y = Num(1, 0, (0, 9), True, "x"), Num(7, 0, (0, 9), True, "y")
    same = (x >= 3) == (y >= 5)  # no and yes: x lacks 2 for a yes, y lacks 3 for a no
    assert not same.truth and same.lack(scaled=False) == 2 and same.lack(False) == 0
    assert (same.say(), same.say(False)) == ("(x >= 3) == (y >= 5)", "(x >= 3) != (y >= 5)")


def test_the_page_is_up_to_date():
    from pathlib import Path
    assert (Path(__file__).parent.parent / "docs" / "building-blocks.md").read_text() == page(), "run python -m behaviorgrad.blocks"
    assert choice in [b.f for b in BLOCKS.values()]
