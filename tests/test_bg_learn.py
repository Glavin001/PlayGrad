"""Students really learn from the derived signals, also where the plain ones fail. The failures found while planning are kept as tests."""
import math

import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
import numpy as np

import behaviorgrad as bg
from behaviorgrad.learn import best_loss, regret_loss, regrets
from behaviorgrad.programs.addition import Adder
from behaviorgrad.programs.delivery import Deliver
from behaviorgrad.programs.jump import Cross
from behaviorgrad.programs.run_up import JustGo, RunUp
from behaviorgrad.programs.workshop import MakeTool, Workshop


@pytest.mark.parametrize("program, teacher", [(MakeTool, "an exact solution"), (Deliver, "an exact solution"), (Adder, "an exact solution"), (JustGo, "a grid"), (Cross, "a grid")])
def test_a_student_learns_and_wins_the_plain_python_game(program, teacher):
    taught = bg.teach(program, budget=400_000)
    assert taught.wins == 1 and taught.teacher == teacher
    states, _ = bg.play(program, taught.choose)
    assert states[-1].stage == bg.WIN


@pytest.mark.parametrize("seed", range(3))
def test_stages_make_a_detour_learnable(seed):
    """Back away first. With the stage it is learnt through time in under a hundred updates."""
    assert bg.teach(RunUp, teacher=bg.Stages(RunUp), budget=500_000, seed=seed).wins == 1


def test_distance_to_the_goal_alone_runs_into_the_door():
    assert bg.teach(JustGo, teacher=bg.Stages(JustGo), budget=500_000).wins == 0


def test_the_grid_finds_the_detour_without_a_stage():
    g, t = bg.Grid(JustGo), bg.task(JustGo)
    states, moves = bg.play(t, lambda s: min(g.moves, key=lambda m: g.after(s, m)))
    assert states[-1].stage == bg.WIN and min(s.x for s in states) < -.7
    assert abs(g.steps(t.start()) - len(moves)) < 2


def test_the_grid_agrees_with_an_exact_solution():
    """Whole quantities need no reading between points, so both must be equal."""
    class Bounded(Workshop):
        trees = log = plank = handle = tool = bg.Count(0, 7)
        trees = bg.Count(0, 1, start=1)
        log = handle = tool = bg.Count(0, 2)
        ore = bg.Count(0, 2)
        plank = bg.Count(0, 6)
        def goal(s): return s.tool >= 1
    g, sol = bg.Grid(Bounded), bg.solve(Bounded)
    for s, far in zip(sol.states[::3], sol.far[::3]):
        assert g.steps(s) == pytest.approx(far, abs=.01)


def test_a_student_learns_from_a_coach():
    """Discrete and continuous. The coach is asked about every option, then plays on from there."""
    class Coached(MakeTool):
        def coach(s):
            if s.ore < 2: return "mine"
            return "build" if s.handle >= 1 else "carve" if s.plank >= 2 else "cut" if s.log >= 1 else "chop"
    class Driven(RunUp):
        def coach(s): return -1. if s.stage == "back_away" else 1.
    for program in (Coached, Driven):
        taught = bg.teach(program, teacher=bg.Coach(program), budget=400_000)
        assert taught.wins == 1 and taught.teacher == "the author's coach"


def test_a_grid_refuses_dice():
    class Windy(bg.Game):
        x = bg.Real(-1, 1, start=0.)
        @bg.action
        def push(s, by: bg.Real(-.1, .1)): s.x += by + (.05 if bg.chance(.5) else -.05)
        def goal(s): return s.x >= .9
    with pytest.raises(bg.TooLarge, match="dice"):
        bg.Grid(Windy)
    assert bg.teach(Windy, budget=400_000).wins == 1  # the slopes through time still teach it


def test_worlds_too_large_are_solved_from_where_the_student_is():
    class Any(MakeTool):
        trees = bg.Count(start=(2, 400))
        log = plank = handle = ore = tool = bg.Count(0, 400, start=(0, 1))
        limit = 20
    with pytest.raises(bg.TooLarge):
        bg.solve(Any)


# Losses

def test_equally_good_moves_share_the_credit():
    steps = jnp.array([[3., 3., 5., math.inf]])
    slope = lambda z: jax.grad(lambda z: best_loss(z, steps).sum())(jnp.array([z]))[0]
    assert np.allclose(slope([9., -9., -9., -9.]), 0, atol=1e-3)  # one of the best is enough
    assert np.allclose(slope([0., 0., 0., 0.]), [-.25, -.25, .25, .25])


def test_a_lost_game_teaches_nothing_and_breaks_nothing():
    steps = jnp.array([[math.inf] * 3, [1., math.inf, 2.]])
    for loss in (best_loss, regret_loss):
        g = jax.grad(lambda z: loss(z, steps).sum())(jnp.zeros((2, 3)))
        assert np.isfinite(g).all() and np.allclose(g[0], 0)
        assert g[1, 0] < 0 < g[1, 1]
    assert regrets(steps)[1].tolist() == [0, 20, 1]


def test_the_command_line(capsys):
    from behaviorgrad.__main__ import find, main
    assert find("run_up:JustGo") is JustGo and find("workshop") is MakeTool
    main(["report", "workshop"])
    assert "wins by following the signal: 1" in capsys.readouterr().out
    main(["show", "workshop"])
    assert "plays carve" in capsys.readouterr().out
