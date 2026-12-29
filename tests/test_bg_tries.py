"""Looking ahead without a grid: plans tried out in the real program."""
import math

import pytest

pytest.importorskip("jax")
import jax.numpy as jnp
import numpy as np

import behaviorgrad as bg
from behaviorgrad.programs.delivery import Deliver
from behaviorgrad.programs.gate import Through
from behaviorgrad.programs.run_up import JustGo, RunUp
from behaviorgrad.programs.workshop import MakeTool


def test_a_plan_really_wins_in_the_steps_it_promises():
    for program, start in ((JustGo, {}), (Through, dict(x=-.3, y=.5))):
        look = bg.Tries(program)
        s = look.task.start(**start)
        way = iter(look.way(s))
        states, moves = bg.play(program, lambda _: next(way), start=s)
        assert states[-1].stage == bg.WIN and next(way, None) is None and len(moves) <= 34


def test_its_judgement_agrees_with_the_grid():
    grid, look, draw = bg.Grid(JustGo), bg.Tries(JustGo), np.random.default_rng(0)
    rows = dict(x=jnp.asarray(draw.uniform(-1.5, 0, 48), jnp.float32), v=jnp.asarray(draw.uniform(-1, 1, 48), jnp.float32), stage=jnp.zeros(48, jnp.int32))
    with np.errstate(divide="ignore"):
        truth = np.log(np.asarray(grid.worths(rows))) / math.log(.97)
    chosen = truth[np.arange(48), look.worths(rows).argmax(1)]
    assert (chosen - truth.min(1)).mean() < .6  # steps lost by its choice, seen by the grid


def test_the_detour_is_learnt_without_a_stage_and_without_a_grid():
    taught = bg.teach(JustGo, teacher=bg.Tries(JustGo))
    assert taught.wins == 1 and taught.teacher == "trying out plans"
    assert bg.play(JustGo, taught.choose)[0][-1].stage == bg.WIN


def test_worlds_too_large_for_a_grid_are_tried_out():
    from behaviorgrad.learn import _pick_teacher
    assert type(_pick_teacher(bg.task(Through), 20_000)).__name__ == "Tries"
    out = bg.report(Through)
    assert out["following the plain slope"].startswith("stops") and out["trying out plans"].startswith("wins") and "the plain slope misleads" in out
    assert "the plain slope misleads" in bg.report(JustGo) and "the plain slope misleads" not in bg.report(RunUp)


def test_it_says_when_it_does_not_apply():
    with pytest.raises(bg.TooLarge, match="continuous"):
        bg.Tries(Deliver)


class Slow(MakeTool):
    def coach(s):
        """Wins, but takes everything it can first: 10 moves where 6 are enough."""
        if s.trees: return "chop"
        if s.log: return "cut"
        if s.plank >= 2: return "carve"
        return "mine" if s.ore < 2 else "build"


@pytest.mark.parametrize("seed", [1, 2])
def test_a_student_can_outdo_its_teacher(seed):
    """The teacher only estimates, so a faster win of the student becomes the new standard."""
    coach = bg.Coach(Slow)
    start = coach.task.start()
    assert coach.steps(start) == 10 and bg.solve(MakeTool).steps(start) == 6
    taught = bg.teach(Slow, teacher=coach, budget=300_000, seed=seed)
    assert taught.cost["lessons improved by the student"] > 0 and len(bg.play(Slow, taught.choose)[1]) == 6
