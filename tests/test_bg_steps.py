"""The record of every step of a calculation, and the student that is taught from it."""
import math
import types

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import behaviorgrad as bg
from behaviorgrad import steps
from behaviorgrad.blocks import BLOCKS
from behaviorgrad.calculation import compiled
from behaviorgrad.learn import Net
from behaviorgrad.programs import matching, roads, tables
from behaviorgrad.programs.doors import Doors
from behaviorgrad.programs.repair import Repair
from behaviorgrad.programs.workshop import MakeTool
from behaviorgrad.record import NoDecision

SLOW = [4.3, 3.4, 2.1, 4.4, 2.1, 3.9, 4.2, 1.6, 1.2, 4.9, 2.5, 3.9, 2.1, 4.7, 2.9, 3.2, 4.8, 4.8, 1.5, 4.3, 3.1]
real = bg.Real(0, 20)


@bg.rule
def fee(x: real):
    rate = .1 if x < 10 else .3
    return 1 + x * rate


@bg.rule
def halve(x: bg.Real(0, 40)):
    n = 0
    while x > 1 and n < 8:
        x = x / 2
        n += 1
    return x + n


@bg.rule
def rolling(a: bg.Many(real, 6)):
    """Two rows at a time: the row before is still read while the new one is written"""
    row = bg.table({j: a[j] for j in range(3)})
    for i in range(3):
        before, row = row, bg.table()
        for j in range(3):
            row[j] = bg.min(before[j], before[(j + 1) % 3]) + a[3 + i]
    return row[0]


# The record

def test_the_record_of_the_shortest_way():
    """6 steps, 21 options. Each says what it gives, what it read and the slope for that"""
    slow, first = dict(zip(roads.shortest.kinds["slow"].over, SLOW)), {0: 0.}
    done = bg.gradient(roads.shortest, slow=slow).steps
    assert [s.name for s in done] == [f"first[{j}]" for j in range(1, 7)] and sum(len(s.options) for s in done) == 21
    for j, s in enumerate(done, 1):
        for i, o in enumerate(s.options):
            far = (j - i) ** .8
            assert o.index == (i,) and o.result == pytest.approx(first[i] + slow[i, j] * far, abs=1e-4)
            assert o.reads == pytest.approx({f"first[{i}]": first[i], f"slow[{i},{j}]": slow[i, j]}, abs=1e-4)
            assert o.slopes == pytest.approx({f"first[{i}]": 1, f"slow[{i},{j}]": far}, abs=1e-4)
        first[j] = min(o.result for o in s.options)
        assert s.result == pytest.approx(first[j], abs=1e-4) and s.options[s.taken].result == pytest.approx(first[j], abs=1e-4)


@pytest.mark.parametrize("f", [roads.shortest, matching.align, tables.matrix_chain, tables.project, tables.best_stretch, tables.no_neighbours, rolling, fee, halve])
def test_slopes_along_the_options_that_count_give_the_gradient(f):
    x = compiled(f).draw(np.random.default_rng(1), 1)[0]
    s = bg.gradient(f, **compiled(f).named(x))
    push = {s.steps[-1].name: 1.}
    for v in reversed(s.steps):
        if v.name in push and not v.answer:
            p = push.pop(v.name)
            for name, slope in v.options[v.taken].slopes.items():
                push[name] = push.get(name, 0) + p * slope
    for k, slope in s.items():
        for i, one in enumerate(slope if isinstance(slope, list) else [slope]):
            assert push.get(k + f.kinds[k].name(i) if isinstance(slope, list) else k, 0) == pytest.approx(one, abs=1e-3)


@pytest.mark.parametrize("f", [roads.shortest, matching.align, tables.income_tax, tables.knapsack, fee, halve, rolling, BLOCKS["carry"].f, BLOCKS["lookup"].f])
def test_the_record_changes_no_result(f):
    r = compiled(f)
    x = r.draw(np.random.default_rng(0), 50)
    assert steps.steps_of(f).values(x)[4] == pytest.approx(np.asarray(r.results(x)), rel=1e-4, abs=1e-3)


def test_numbers_with_places():
    f, g = roads.shortest, bg.gradient(roads.shortest, slow=SLOW)
    assert g == bg.gradient(f, slow=dict(zip(f.kinds["slow"].over, SLOW))) and "slow[5,6]: +1" in repr(g)
    assert f(SLOW) == pytest.approx(g.value, abs=1e-4)
    with pytest.raises(ValueError, match="21 numbers"):
        f(SLOW[1:])


def test_a_table_says_what_is_wrong():
    first = bg.table()
    first[0] = 1
    assert 0 in first and 1 not in first and first[0] == 1
    with pytest.raises(KeyError, match="never written"):
        first[1]
    with pytest.raises(TypeError, match="whole numbers"):
        first["a"]
    assert bg.table(outside=bg.INF)[7] == math.inf


def test_tables_keep_apart():
    """Two in one line, and one that a line makes in every round"""
    assert {c.table.split(" ")[0] for c in steps.steps_of(tables.best_stretch).cells if "tables.py" in c.table and c.home} == {"here", "best"}
    x = [3., 1., 2., .5, .25, 0.]
    done = {s.name: s for s in bg.gradient(rolling, a=x).steps}  # row[round, place]
    assert done["row[2,0]"].result == done["row[2,0]"].options[0].result == 1.75
    choice = next(s for s in done.values() if s.kind == "min" and s.name.endswith("[2,0]"))
    assert [list(o.reads) for o in choice.options] == [["row[1,0]"], ["row[1,1]"]]

    @bg.rule
    def kept(x: real):
        t = bg.table()
        t[0] = bg.min(x, 5)
        old = t[0]  # a name has a place of its own, so the number is still there after the next line
        t[0] = bg.max(x, 7)
        return t[0] + old
    assert steps.steps_of(kept).values(compiled(kept).rows([dict(x=3.)]))[4] == pytest.approx([10]) and not steps.obstacles(kept)

    @bg.rule
    def lost(x: real):
        t = bg.table()
        t[0] = bg.min(x, 5)
        old = types.SimpleNamespace(number=t[0])  # nobody can tell where an object keeps it
        t[0] = bg.max(x, 7)
        return t[0] + old.number
    with pytest.raises(bg.NoSteps, match="written there since"):
        steps.steps_of(lost)
    assert any("written there since" in p for p in bg.report(lost)["problems"])


def test_how_often_a_number_fits():
    @bg.rule
    def rest(x: bg.Real(0, 9)): return x % 3
    fits, left = bg.gradient(rest, x=4.5).steps
    assert (fits.kind, fits.result, fits.options[fits.taken].index) == ("fits", 1, (1,)) and left.options[0].slopes == {"x": 1, fits.name: -3}


# The student

def test_ten_runs_teach_the_shortest_way(monkeypatch):
    ran, values = [], steps.Steps.values
    monkeypatch.setattr(steps.Steps, "values", lambda self, x, *a: ran.append(len(x)) or values(self, x, *a))
    t = bg.teach(roads.shortest, budget=10, guide="steps")
    assert ran == [10] and t.cost["runs of the program"] == 10
    assert t.error / t.spread < .05 and set(t.steps.finds.values()) == {1}

    def refuse(*_): raise AssertionError("the student may not see the right steps when it works alone")
    x = compiled(roads.shortest).draw(np.random.default_rng(5), 20)
    alone = np.asarray(t.on(x))
    monkeypatch.setattr(steps.Steps, "values", refuse)
    monkeypatch.setattr(steps.Steps, "_run", refuse)
    assert (np.asarray(t.on(x)) == alone).all()
    monkeypatch.undo()
    error, spread = t.steps.error(roads.ways(10))  # the same program with 10 places
    assert error / spread < .25


@pytest.mark.parametrize("f, limit", [(fee, .05), (halve, .05), (BLOCKS["lookup"].f, .05)])
def test_it_follows_an_if_a_loop_and_a_position(f, limit):
    t = bg.teach(f, budget=50, guide="steps", updates=2000)
    assert t.error / t.spread < limit


def test_stops_keep_the_student_and_change_nothing():
    x = compiled(roads.shortest).draw(np.random.default_rng(0), 70)  # more runs than one update uses, so the choice of runs counts too
    plain, stopped = steps.teach(roads.shortest, x, updates=40, simple=False), steps.teach(roads.shortest, x, updates=40, stops=(0, 7, 40), simple=False)
    same = lambda a, b: all((u == v).all() for u, v in zip(jax.tree.leaves(a), jax.tree.leaves(b)))
    assert same(plain.params, stopped.params) and plain.history == stopped.history and plain.kept == ()
    assert [n for n, _ in stopped.kept] == [0, 7, 40]
    assert same(stopped.kept[-1][1], stopped.params) and not same(stopped.kept[1][1], stopped.params)


def test_steps_are_the_default_unless_a_line_stands_in_the_way():
    assert bg.teach(roads.shortest, budget=5, updates=20).teacher == "every step of the program"
    assert steps.obstacles(tables.knapsack) and bg.teach(tables.knapsack, budget=5, updates=20).teacher == "results and the gradient"
    assert bg.teach(roads.shortest, budget=5, updates=20, student=Net(1)).teacher == "results and the gradient"


def test_one_formula_is_taught_as_before():
    product = BLOCKS["multiply"].f
    with pytest.raises(NoDecision):
        steps.steps_of(product)
    assert bg.teach(product, budget=20, guide="steps", updates=200).error == bg.teach(product, budget=20, updates=200).error
    with pytest.raises(ValueError, match="bg.rule"):
        bg.teach(MakeTool, guide="steps")


def test_the_report_names_lines_that_cannot_be_learned():
    says = lambda f: [p for p in bg.report(f)["problems"] if "in steps" in p]
    for f in (roads.shortest, roads.ways(10), matching.align, tables.project, tables.matrix_chain, fee, halve):
        assert not says(f)
    assert "best[" in says(tables.knapsack)[0] and "tables.py" in says(tables.knapsack)[0]
    assert not says(BLOCKS["python min and max"].f)

    @bg.rule
    def above(a: bg.Many(real, 4)):
        got = []
        for x in a:
            if x > 10:
                got.append(x)
        return max(got, default=0)
    said, = says(above)
    assert "earlier `if`s decide" in said and "gets longer on one side only" in said and f"test_bg_steps.py:{above.__code__.co_firstlineno + 4} cannot become one step" in said


def test_the_fixed_numbers_of_a_formula_are_told():
    """(j - i) ** .8 stands in the program. The student gets the number, also for roads longer than any it was taught with, and learns what to do with it"""
    small, large = steps.Desk(roads.shortest), steps.Desk(roads.ways(9), like=steps.Desk(roads.shortest))
    for d, n in (small, 6), (large, 8):
        q = {k: np.asarray(v) for k, v in d.parts.items()}
        assert q["told"].shape[2] == 1 and np.unique(q["told"][q["ok"]].round(4)).tolist() == pytest.approx([k ** .8 for k in range(1, n + 1)], abs=1e-4)
    assert steps._fixed(("+", ("*", "x", 3), ("/", ("-", "y", 2), 4))) == [3, 2, .25]
    assert steps.Desk(matching.align).parts["told"].shape[2] == 0 or not np.ptp(np.asarray(steps.Desk(matching.align).parts["told"]), (0, 1)).any()


# Games

@pytest.mark.parametrize("program", [Doors, Repair])
def test_hidden_things_are_taught_by_the_gradient(program):
    """The best moves of a player who sees everything skip the note and the tests"""
    t = bg.teach(program)
    assert "gradient" in t.teacher and t.wins == 1 and bg.Solution(program).torn()


def test_the_others_are_taught_as_before():
    assert not bg.Solution(MakeTool).torn()
    a, b = bg.teach(MakeTool, budget=3000), bg.teach(MakeTool, teacher=bg.Solution(MakeTool), budget=3000)
    assert "exact solution" in a.teacher and a.cost == b.cost and a.history == b.history
