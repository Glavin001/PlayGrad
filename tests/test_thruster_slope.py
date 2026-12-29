"""A thruster that is off gets the slope it has when it turns on. Everything else is the normal task."""
import jax
import jax.numpy as jnp
import numpy as np

from nablapo.config import resolve
from playgrad.engine import Engine
from playgrad.levels import Level
from playgrad.stability.arms import ARMS
from playgrad.transfer import EngineTask, ThrusterSlopeTask, overrides, resolved_transfer
from scripts.official_nabla import CONFIG, ROOT

SCENE = "m/h16_thrustcontrol_right"


def test_the_cap_follows_the_noise():
    base = resolved_transfer("l/h15_swing_up")[0]
    result = resolve(ROOT / CONFIG, [*overrides("l/h15_swing_up"), *ARMS["cap-noise"].overrides])
    assert {k for k in base.values if base.values[k] != result.values[k]} == {"learner.targets.action_bound"}
    assert result.values["learner.targets.action_bound"] == 1 + 2 * result.values["learner.window.act_noise"]
    assert ARMS["cap-noise"].patches == ARMS["uncapped"].patches


def test_only_the_slope_of_an_off_thruster_differs():
    base = resolved_transfer(SCENE)[0]
    result = resolve(ROOT / CONFIG, [*overrides(SCENE), *ARMS["thruster-slope"].overrides])
    assert {k for k in base.values if base.values[k] != result.values[k]} == {"task.family"}
    assert ARMS["thruster-slope"].patches == ARMS["uncapped"].patches == ARMS["fp32-targets"].patches

    level = Level(SCENE)
    engine = object.__new__(Engine)  # no physics step
    engine.level, engine.model, engine.scene, engine.initial = level, level.model, level.scene, level.reset()
    engine.info, engine.products = dict(engine="forest", key="stub", built=False, com_words=0), jnp.zeros(level.model.npair, jnp.int32)
    task, plain = ThrusterSlopeTask(result.config.task), EngineTask(base.config.task)
    task.__dict__["physics"] = plain.__dict__["physics"] = engine
    q, v = (jnp.float32(engine.initial[k]) for k in ("q", "v"))
    push = lambda env: lambda a: level.controls(q, v, env.applied(a), xp=jnp)  # noqa: E731  what the physics receives
    new, old = push(task.make_env()), push(plain.make_env())

    a = jnp.float32(np.random.default_rng(0).uniform(-1.5, 1.5, (400, 6)))
    np.testing.assert_allclose(jax.vmap(new)(a), jax.vmap(old)(a), atol=2e-3)  # off is 1e-4 of full power
    slope = lambda f: np.asarray(jax.vmap(jax.jacrev(f))(a))  # noqa: E731
    x, y, off = slope(new), slope(old), np.asarray(a) <= 0
    full = np.abs(y).max(0)
    for k in range(6):
        if k < 4:
            np.testing.assert_array_equal(x[..., k], y[..., k])
        else:
            assert not y[off[:, k], :, k].any() and full[:, k].any()  # the problem
            np.testing.assert_allclose(np.abs(x[..., k]), np.tile(full[:, k], (400, 1)), rtol=1e-5)  # the same slope, on or off
            np.testing.assert_array_equal(x[~off[:, k], :, k], y[~off[:, k], :, k])
