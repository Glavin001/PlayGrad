"""Many programs at once have to say exactly what the solver and the reader say of one."""
import random

import numpy as np
import pytest

pytest.importorskip("jax")
import behaviorgrad as bg
from behaviorgrad import bulk
from behaviorgrad.reading import Reader


def made(r):
    """A program with branches, limits, reads of other quantities, and moves that may be refused"""
    names = "abc"[:r.randint(2, 3)]
    room = {k: r.randint(2, 6) for k in names}

    def move():
        a, b = r.sample(names, 2)
        n, sort = r.randint(1, 3), r.randrange(6)

        def act(s):
            x, y = getattr(s, a), getattr(s, b)
            if sort == 0:
                if x >= n: new = {a: x - n, b: y + 1}
                elif y > x: new = {a: x + 1}
                else: new = {b: 0}
            else:
                m = bg.min(x, room[b] - y)
                new = [None, {a: y, b: x}, {a: x - m, b: y + m}, {a: (x * 2 + n) % (room[a] + 1)}, {a: bg.abs(x - y)}, {a: bg.where(x > y, x // 2, y + n)}][sort]
            for k, v in new.items():
                bg.need(0 <= v)
                bg.need(v <= room[k])
                setattr(s, k, v)
        return bg.action(act)
    want, low = {k: r.randint(0, room[k]) for k in r.sample(names, r.randint(1, 2))}, r.random() < .5
    def goal(s): return all(getattr(s, k) >= v if low else getattr(s, k) == v for k, v in want.items())
    fields = {k: bg.Count(0, room[k], start=r.randint(0, room[k])) for k in names}
    return type("Made", (bg.Game,), fields | {f"act{i}": move() for i in range(r.randint(2, 4))} | dict(goal=goal))


def test_same_as_one_by_one():
    r = random.Random(4)
    programs = [made(r) for _ in range(80)]
    some = bulk.solve(programs, most=60, chunk=32)
    quantities, options, pairs = bulk.read(some)
    compared = 0
    for p, program in enumerate(programs):
        where = np.flatnonzero(some.kept == p)
        if len(where) and some.won[where[0], 0]:
            continue  # won before the first move
        try:
            one = bg.solve(program, most=60)
        except bg.TooLarge:
            assert not len(where)
            continue
        i, n, f, m = where[0], len(one.states), len(one.task.fields), len(one.task.moves)
        assert some.count[i] == n and some.far[i, :n].tolist() == one.far
        assert some.state[i, :n, :f].tolist() == [list(s.dict().values()) for s in one.states]
        read = Reader(program)
        for j, s in enumerate(one.states):
            assert some.next[i, j, :m].tolist() == [to[0][2] for to in one.next[j]]
            if s.stage != bg.WIN:
                for a, b in zip(read(s), (quantities[i, j, :f], options[i, j, :m], pairs[i, j, :m, :f])):
                    assert np.allclose(a, b)
                compared += 1
    assert compared > 300


class Two(bg.Game):
    a, b = bg.Count(0, 9, start=5), bg.Count(0, 9, start=2)
    @bg.action
    def swap(s): s.a, s.b = s.b, s.a
    @bg.action
    def pour(s):
        m = bg.min(s.a, 9 - s.b)
        s.a -= m
        s.b += m
    def goal(s): return s.b >= 6


def test_a_goal_moves_to_before_a_move():
    r = bulk.Rules(Two)
    assert r.code.show(r.won) == "((b - 6) >= 0)"
    assert r.code.show(r.before(r.won, 0)) == "((a - 6) >= 0)"
    assert "wins if: (((b + min(a, (9 - b))) - 6) >= 0)" in r.show()


def test_without_some_moves():
    far = bulk.solve([Two, Two, Two], less=[[], [1], [0, 1]]).without
    assert far.tolist() == [1, np.inf, np.inf]


def test_what_does_not_fit_is_refused():
    class Open(Two):
        a = bg.Count(start=1)

    class Lucky(Two):
        @bg.action
        def throw(s):
            if bg.chance(.5): s.a = 0

    class Dear(Two):
        @bg.action
        def buy(s): return 3

    class Halves(Two):
        @bg.action
        def cut(s): s.a = s.a / 2
    for p in (Open, Lucky, Dear, Halves):
        with pytest.raises(bulk.Unfit):
            bulk.Rules(p)

    class Out(Two):
        @bg.action
        def more(s): s.a += 1
    with pytest.raises(ValueError, match="leaves the range"):
        bulk.solve([Out])
