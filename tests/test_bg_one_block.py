"""Item 2c of docs/roadmap.md: functions from outside as one step (bg.outside), simulators, the study of them, and formulas with many weights that the student is not told"""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

import behaviorgrad as bg
from behaviorgrad import simple, steps
from behaviorgrad.programs import simulators
from behaviorgrad.programs.scores import KINDS, OPTIONS, Weights


def script(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).parents[1] / f"reports/behaviorgrad/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study, small = script("one_block"), script("many_weights")
SEED = 21


# A function from outside as one step

def spring(z): return [z[0] + .1 * z[1], z[1] + .1 * (z[2] - np.sin(z[0]))]                     # numpy, as an engine without JAX
def spring_slopes(z): return [[1, .1, 0], [-.1 * np.cos(z[0]), 1, .1]]


def swing(move):
    @bg.rule
    def path(push: bg.Many(bg.Real(-1, 1), over=range(3))):
        state = [.5, 0.]
        for t in range(3):
            state = move(state, push[t])
        return state[0]
    return path


def test_an_engine_with_its_own_gradient_gives_the_same_lessons_as_jax():
    import jax.numpy as jnp
    ours = swing(bg.outside(spring, gradient=spring_slopes, gives=2))
    jax_ = swing(bg.outside(lambda z: jnp.stack([z[0] + .1 * z[1], z[1] + .1 * (z[2] - jnp.sin(z[0]))])))
    x = np.random.default_rng(0).uniform(-1, 1, (4, 3)).astype(np.float32)
    a, b = steps.steps_of(ours).values(x), steps.steps_of(jax_).values(x)
    assert all(np.allclose(np.asarray(u, float), np.asarray(v, float), atol=1e-6, equal_nan=True) for u, v in zip(a, b))
    state = [.5, 0.]
    for p in x[0]:
        state = spring([*state, p])
    assert np.isclose(float(ours(push=list(x[0]))), state[0], atol=1e-6) and np.isclose(a[-1][0], state[0], atol=1e-6)  # also as ordinary Python
    lines = steps.Desk(ours).lines
    assert len(lines) == 2 and all(s.outside for s in steps.steps_of(ours).steps)  # each number that comes out is a formula of its own
    with pytest.raises(TypeError, match="gives=4"):
        bg.outside(spring, gradient=spring_slopes)


def test_a_block_is_left_to_a_network_and_the_rest_to_rules():
    f = swing(bg.outside(lambda z: z[:2] + .1 * z[1:3]))  # a straight line, which a rule would find at once
    x = np.random.default_rng(0).uniform(-1, 1, (8, 3)).astype(np.float32)
    assert not steps.teach(f, x, updates=2).left
    assert set(steps.teach(f, x, updates=2, simple="inside").left) == set(steps.Desk(f).lines)


def test_the_weight_of_the_slopes():
    s = simulators.Simulator("tanks", 2, SEED)
    x = s.draw(np.random.default_rng(0), 3, 8)
    last = [steps.teach(s.program(3), x, updates=30, simple="inside", slope_weight=w).history[-1][1] for w in (0., 1.)]
    without = steps.teach(s.program(3), x, updates=30, simple="inside", show=steps.SHOW[:3]).history[-1][1]
    assert np.isclose(last[0], without, rtol=1e-3) and last[1] > last[0]


# The simulators and the study

@pytest.mark.parametrize("kind", simulators.KINDS)
def test_the_program_does_what_the_simulator_does(kind):
    s = simulators.Simulator(kind, 2, SEED)
    x = s.draw(np.random.default_rng(1), 4, 5)
    states, hits = s.path(x)
    assert np.allclose(steps.steps_of(s.program(4)).values(x)[-1], states[:, -1, 0], atol=1e-5)
    assert states.shape == (5, 4, s.states) and np.isfinite(states).all() and hits.shape == (5, 4)
    z = study.lessons(s, x)
    assert np.allclose([s.block(row) for row in z[0]], z[1], atol=1e-5)


def test_slopes_of_a_block_are_right_away_from_a_collision():
    import jax
    for kind, N in study.MARKED:
        s = simulators.Simulator(kind, N, SEED)
        z, y, _ = study.lessons(s, s.draw(np.random.default_rng(1), 5, 40))
        J, e = np.asarray(jax.vmap(jax.jacfwd(s.block))(z)), 1e-2
        off = [np.abs((np.asarray(jax.vmap(s.block)(z + e * np.eye(s.inputs, dtype=np.float32)[i])) - np.asarray(jax.vmap(s.block)(z - e * np.eye(s.inputs, dtype=np.float32)[i]))) / (2 * e) - J[:, :, i]).max(1) for i in range(s.inputs)]
        assert np.median(off) < .01


def test_the_study_asks_only_what_it_should(monkeypatch):
    monkeypatch.setitem(study.WHO, "gradient", (*study.WHO["gradient"][:3], 200))
    row = study.job("springs", 1, SEED, "gradient", 32, study.BUILDING)
    assert set(row["error"]) == {1, 5} and row["error"][1][0] < .5 < row["still"][1][0] and row["left"] == 2 and 0 < row["hits"] < row["lessons"] == 160
    json.dumps(row)


def test_runs_needed_factors_and_every_outcome(capsys):
    def row(who, runs, error, seed=100): return dict(kind="springs", N=4, seed=seed, who=who, runs=runs, error={"10": [error, error]}, line={"10": [.4, .4]}, still={"10": [1., 1.]}, lessons=5 * runs, hits=runs)
    tens = lambda *errors: [row("gradient", 2 ** (i + 2), e) for i, e in enumerate(errors)]
    assert study.needed(tens(.4, .1, .1), 10) == pytest.approx(2 ** 2.5) and study.needed(tens(.1, .1), 10) == 4        # the limit is .2
    assert study.needed(tens(.1, .3, .1), 10) > 8 and study.needed(tens(.1, .3), 10) is None and study.needed(tens(None, .1), 10) > 7.5
    assert study.factor(4, None, 2048) == 512 and study.factor(None, 1024, 2048) == .5 and study.factor(None, None, 2048) is None
    assert study.verdict([10] * 9 + [1]).startswith("mark met") and study.verdict([10] * 8 + [1, 1]).startswith("between")
    assert study.verdict([2] * 6 + [20] * 4).startswith("below") and study.verdict([None] * 5 + [20] * 5).startswith("limit not reached")
    study.show([row(who, r, .1 if r >= good else .5, s) for who, good in (("gradient", 8), ("no gradient", 256)) for r in study.RUNS for s in study.SEEDS])
    said = capsys.readouterr().out
    assert "factor 32.0" in said and "counting allows 13" in said and "mark met" in said


def test_the_small_check():
    assert max(small.errors("best", 10, 1, "gradient", SEED).values()) < 1e-4 < small.errors("best", 10, 1, "no gradient", SEED)[1]


# Formulas with many weights


def lessons(weights, n, runs): return weights.draw(np.random.default_rng(SEED), n, runs)


def off(student, weights, n, fine=False):
    x = weights.draw(np.random.default_rng(5), n, 50)
    right = weights.right(x)
    return np.abs(np.asarray(student.on(x, weights.program(n, fine))) - right).mean() / right.std()


@pytest.mark.parametrize("kind", KINDS)
def test_numpy_and_the_finer_steps_say_the_same_as_the_program(kind):
    weights = Weights(kind, 4, SEED)
    x = lessons(weights, 4, 3)
    names = bg.calculation.compiled(weights.program(4)).named
    for fine in (False, True):
        f = weights.program(4, fine)
        assert np.allclose([float(f(**names(row))) for row in x], weights.right(x), atol=1e-5)
    assert min(weights.share(5)) >= 1 / 6 and len(weights.share(5)) == OPTIONS


def test_one_run_is_enough_with_the_gradient_and_a_hundred_numbers():
    weights = Weights("best", 100, SEED)
    f, x = weights.program(5), lessons(weights, 5, 1)
    student = steps.teach(f, x, tell=False)
    assert not student.left and off(student, weights, 10) < 1e-4
    with pytest.raises(steps.NoSteps, match=f"More than {steps.HANDS}"):
        steps.steps_of(Weights("best", steps.HANDS + 1, SEED).program(2))


def test_without_the_gradient_the_same_formula_is_found_from_more_runs():
    weights = Weights("best", 10, SEED)
    f, x = weights.program(5), lessons(weights, 5, 4)
    student = steps.teach(f, x, show=steps.SHOW[:3], tell=False)  # 20 lessons for each option, 12 slopes, a start and a product
    assert not student.left and off(student, weights, 25) < 1e-4
    few = steps.teach(f, x[:2], show=steps.SHOW[:3], tell=False, updates=5)
    assert few.left and not steps.teach(f, x[:2], tell=False).left


@pytest.mark.parametrize("kind", ["best", "route"])
def test_finer_steps_get_one_formula_for_each_weight(kind):
    weights = Weights(kind, 4, SEED)
    student = steps.teach(weights.program(5, True), lessons(weights, 5, 5), show=steps.SHOW[:3], tell=False)
    assert not student.left and off(student, weights, 25, True) < 1e-4


def test_the_weights_can_be_hidden():
    weights = Weights("best", 3, SEED)
    f = weights.program(3)
    assert np.ptp(np.asarray(steps.Desk(f).few["told"])) > 0
    hidden = steps.Desk(f, tell=False)
    assert not np.asarray(hidden.few["told"]).any() and not np.asarray(steps.Desk(weights.program(6), like=hidden).few["told"]).any()


def test_a_change_on_the_way_shifts_the_answer_as_in_the_program():
    weights = Weights("route", 4, SEED)
    student = steps.teach(weights.program(5), lessons(weights, 5, 5), tell=False)
    x, by = weights.draw(np.random.default_rng(1), 6, 60), np.random.default_rng(2).uniform(-2, 2, 60)
    f = weights.program(6)
    step = [i for i, s in enumerate(steps.steps_of(f).steps) if s.kind == "max"][3 * 2 + 1]  # after the third time step, the second place
    got = np.asarray(student.on(x, f, (step, by))) - np.asarray(student.on(x, f))
    want = weights.right(x, (2, 1, by)) - weights.right(x)
    assert np.allclose(got, want, atol=1e-4)
    assert (np.abs(want) < 1e-9).any() and (np.abs(want - by) < 1e-9).any()  # sometimes nothing changes, sometimes everything


def test_a_slope_that_follows_from_another_number_read():
    rng = np.random.default_rng(0)
    read, told, where = rng.uniform(-1, 1, (8, 4)), np.zeros((8, 1)), np.zeros((8, 1))
    gives = read @ [1, 2, 0, -3] + 2 * read[:, 1] * read[:, 2] + .5 * read[:, 0] ** 2 + 7
    slopes = np.stack([1 + read[:, 0], 2 + 2 * read[:, 2], 2 * read[:, 1], np.full(8, -3.)], 1)
    yes = np.ones(read.shape, bool)
    s = simple.straight(read, yes, gives, told, where, slopes, yes)
    assert s.done and [(a, b) for a, b, _ in s.pairs] == [(0, 0), (1, 2)] and np.allclose([w for *_, w in s.pairs], [.5, 2])
    assert not simple.straight(read, yes, gives, told, where, -slopes, yes).done  # the opposite sign does not fit the results
    assert simple.follows(slopes[:4, 0], read[:4], 1e-6) is None                  # too few lessons to be sure


def test_values_without_slopes_and_one_step_at_a_time(monkeypatch):
    weights = Weights("route", 4, SEED)
    f, x = weights.program(4), lessons(weights, 4, 6)
    both = [steps.steps_of(f).values(x, slopes=s) for s in (True, False)]
    assert all(np.allclose(a, b, atol=1e-6) for i, (a, b) in enumerate(zip(*both)) if i != 1) and not both[1][1].any()
    larger, xs = weights.program(9), lessons(weights, 9, 6)
    students = [steps.teach(f, x, show=show, tell=False, simple=False, updates=20) for show in (steps.SHOW, ())]  # one looks up one number, the other a mix
    at_once = [np.asarray(s.on(xs, larger)) for s in students]
    monkeypatch.setattr(steps, "WIDE", 1)
    for s, was in zip(students, at_once):
        assert np.allclose(np.asarray(s.on(xs, larger)), was, rtol=1e-3, atol=1e-3)


