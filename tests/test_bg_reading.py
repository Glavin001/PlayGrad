"""The same description for every program, and nothing in it that gives the answer away."""
import pytest

import behaviorgrad as bg
from behaviorgrad.programs.run_up import JustGo
from behaviorgrad.programs.workshop import Workshop
from behaviorgrad.reading import OPTION, PAIR, QUANTITY, Reader


class Tool(Workshop):
    def goal(s): return s.tool >= 1


def test_it_says_what_options_do_and_what_they_need():
    t = bg.task(Tool)
    quantities, options, pairs = Reader(t)(t.start())  # two trees, nothing else
    names, moves = list(t.fields), [m.name for m in t.moves]
    assert len(quantities) == len(names) and len(options) == len(moves) and {len(p) for p in pairs} == {len(names)}
    assert {len(q) for q in quantities} == {QUANTITY} and {len(o) for o in options} == {OPTION} and {len(x) for p in pairs for x in p} == {PAIR}
    chop, cut, build = (moves.index(k) for k in ("chop", "cut", "build"))
    log, trees, tool = (names.index(k) for k in ("log", "trees", "tool"))
    assert options[chop][:2] == [1, 0] and options[cut][:2] == [0, 1]
    assert pairs[chop][trees][0] == -.5 and pairs[chop][log][0] == .5      # one down, one up
    assert pairs[cut][log][3] == .5 and pairs[chop][log][3] == 0           # one log short
    assert options[build][3] == 1 and options[chop][3] == 0                # would reach the goal, also while it is not allowed
    assert quantities[tool][2] == -1 and quantities[log][2] == 0           # one more tool is one step closer


def test_names_and_order_do_not_matter():
    class Other(bg.Game):  # the same workshop, written in another order and with other words
        g = f = e = d = c = bg.Count()
        w = bg.Count(start=2)
        @bg.action
        def six(s): bg.need(s.d >= 1 and s.e >= 2); s.d -= 1; s.e -= 2; s.f += 1
        @bg.action
        def one(s): bg.need(s.w >= 1); s.w -= 1; s.g += 1
        def goal(s): return s.f >= 1
    class Same(bg.Game):
        tree = bg.Count(start=2)
        log = plank = handle = ore = tool = bg.Count()
        @bg.action
        def chop(s): bg.need(s.tree >= 1); s.tree -= 1; s.log += 1
        @bg.action
        def build(s): bg.need(s.handle >= 1 and s.ore >= 2); s.handle -= 1; s.ore -= 2; s.tool += 1
        def goal(s): return s.tool >= 1
    a, b = (Reader(p)(bg.task(p).start()) for p in (Other, Same))
    assert sorted(a[0]) == sorted(b[0]) and sorted(a[1]) == sorted(b[1]) and sorted(sorted(p) for p in a[2]) == sorted(sorted(p) for p in b[2])


def test_it_says_when_it_does_not_apply():
    with pytest.raises(TypeError, match="bg.Count"):
        Reader(JustGo)
    t = bg.task(Tool)
    with pytest.raises(ValueError, match="over"):
        s = t.start()
        for m in bg.solve(Tool).way(s):
            s = t.step(s, m)
        Reader(t)(s)


def test_turns_tell_moves_apart_that_look_the_same_now():
    class Two(bg.Game):
        a, b = bg.Count(0, 9, start=5), bg.Count(0, 9, start=2)
        @bg.action
        def trade(s): s.a -= 3; s.b += 3
        @bg.action
        def swap(s): x, y = s.a, s.b; s.a = y; s.b = x
        def goal(s): return s.b >= 9
    t = bg.task(Two)
    read, start = Reader(t), t.start()
    now, turns = read(start)[2], read.turns(start)
    assert [p[0] for p in now[0]] == [p[0] for p in now[1]]          # both take 3 from a and give them to b
    assert turns[0] == [[(1, 1), (0, 0)], [(0, 0), (1, 1)]]          # a trade keeps doing so
    assert turns[1] == [[(0, 0), (1, 1)], [(1, 1), (0, 0)]]          # a swap depends on the other one
