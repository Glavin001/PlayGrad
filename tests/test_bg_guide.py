"""The known method is a hint, not the answer: students may go beyond it."""
import math
import random

import pytest

pytest.importorskip("jax")
import jax.numpy as jnp
import numpy as np

import behaviorgrad as bg
from behaviorgrad.batch import batch
from behaviorgrad.learn import _in_batches
from behaviorgrad.programs.delivery import Deliver
from behaviorgrad.programs.gate import Clumsy
from behaviorgrad.programs.sorting import Sort4, Sort5
from behaviorgrad.programs.workshop import MakeTool


def sorts(moves, places):
    """Run a written algorithm on every possible row, without the language."""
    for p in range(2 ** places):
        row = [p >> i & 1 for i in range(places)]
        for m in moves:
            i, j = (int(x) - 1 for x in m.args[0][1].split("-"))
            row[i], row[j] = min(row[i], row[j]), max(row[i], row[j])
        if row != sorted(row):
            return False
    return True


def test_the_goal_accepts_every_right_algorithm():
    """12 best ways to sort four places, and all of them really sort. So does the author's, and it is longer."""
    sol, start = bg.solve(Sort4), bg.task(Sort4).start()
    def ways(s): return [[]] if s.stage == bg.WIN else [[m] + w for m in sol.best(s) for w in ways(sol.task.step(s, m))]
    found = ways(start)
    assert sol.steps(start) == 5 and len(found) == bg.lines(sol)[0] == 12 and all(sorts(w, 4) for w in found)
    assert bg.Coach(Sort4).steps(start) == 6 and bg.solve(Sort5).steps(bg.task(Sort5).start()) == 9


@pytest.mark.parametrize("guide, steps", [("method", 6), ("relax", 5), ("true", 5)])
def test_only_the_method_guide_holds_a_student_to_the_method(guide, steps):
    taught = bg.teach(Sort4, guide=guide, teacher=None if guide == "true" else bg.Coach(Sort4))
    states, moves = bg.play(Sort4, taught.choose)
    assert taught.wins == 1 and len(moves) == steps and sorts(moves, 4)


def early(s): return "chop" if s.trees else "cut" if s.log else "carve" if s.plank >= 2 else "mine" if s.ore < 2 else "build"
def late(s): return "chop" if s.trees and not s.log and s.plank < 2 and not s.handle else "cut" if s.log and s.plank < 2 and not s.handle else "carve" if s.plank >= 2 and not s.handle else "mine" if s.ore < 2 else "build"


def test_several_known_ways_are_judged_by_the_best_of_them():
    t = bg.task(MakeTool)
    both, one, other = bg.Coach(t, early, late), bg.Coach(t, early), bg.Coach(t, late)
    s = t.start()
    assert one.steps(s) > other.steps(s) == both.steps(s) == 6
    assert bg.teach(t, ways=[early]).teacher == "the author's coach"


@pytest.mark.parametrize("program, ways", [(MakeTool, (early, late)), (Clumsy, ())])
def test_compiled_ways_judge_like_plain_ones(program, ways):
    coach, b, rng = bg.Coach(program, *ways), batch(program), random.Random(0)
    t = coach.task
    moves, states = t.settings(3) if t.controls else t.moves, []
    while len(states) < 12:  # moments of random games
        s = t.start(rng)
        for _ in range(rng.randrange(6)):
            s = t.step(s, rng.choice(moves), rng)
        if s.stage not in (bg.WIN, bg.LOSE):
            states.append(s)
    options, rows = jnp.array([[float(v) for _, v in m.args] for m in moves]) if t.controls else jnp.arange(len(moves)), b.pack(states)
    fast = np.asarray(_in_batches(coach, b, options, coach.most, rows)(rows))
    for s, line in zip(states, fast):
        for m, f in zip(moves, line):
            slow = coach.after(s, m)
            assert f == slow or min(f, slow) >= coach.most - 1 and math.inf in (f, slow) or bool(t.controls) and abs(f - slow) <= 1  # 32 against 64 bits


def test_it_says_when_a_guide_does_not_apply():
    with pytest.raises(ValueError, match="relax, true, method"):
        bg.teach(MakeTool, guide="strict")
    with pytest.raises(ValueError, match="lucky"):
        bg.teach(Deliver, guide="true")
