"""The games of a batch get random ages at the start, as in NablaPO's own code. Nothing else may differ from the normal task."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nablapo.config import resolve
from playgrad.engine import Engine
from playgrad.levels import Level
from playgrad.stability.arms import ARMS
from playgrad.transfer import EngineTask, SpreadStartTask, overrides, resolved_transfer
from scripts.official_nabla import CONFIG, ROOT


@pytest.mark.parametrize("scene", ("l/h15_swing_up", "l/h2_car_ramp", "l/mjc_hopper", "l/mjc_walker", "l/car_swing_around",
                                   "l/car_launch", "l/rail", "l/lever_puzzle", "l/grasp_hard", "s/h9_explode_then_thrust_over"))
def test_only_the_age_differs(scene):
    resolved_transfer(scene)
    new, old = (resolve(ROOT / CONFIG, [*overrides(scene), *ARMS[a].overrides]) for a in ("uncapped-noise-spread", "uncapped-noise"))
    assert {k for k in old.values if old.values[k] != new.values[k]} == {"task.family"}
    assert ARMS["uncapped-noise-spread"].patches == ARMS["uncapped-noise"].patches

    cap2 = resolve(ROOT / CONFIG, [*overrides(scene), *ARMS["cap2-noise-spread"].overrides])
    assert {k: (new.values[k], cap2.values[k]) for k in new.values if new.values[k] != cap2.values[k]} == {"learner.targets.action_bound": (3., 2.)}
    assert ARMS["cap2-noise-spread"].patches == ARMS["uncapped-noise-spread"].patches

    level = Level(scene)
    engine = object.__new__(Engine)  # no physics step
    engine.level, engine.model, engine.scene, engine.initial = level, level.model, level.scene, level.reset()
    engine.info, engine.products = dict(engine="forest", key="stub", built=False, com_words=0), jnp.zeros(level.model.npair, jnp.int32)
    task, plain = SpreadStartTask(new.config.task), EngineTask(old.config.task)
    task.__dict__["physics"] = plain.__dict__["physics"] = engine
    a, b, n, key = task.make_env(), plain.make_env(), 4096, jax.random.PRNGKey(0)
    same = lambda x, y: all(jax.tree.leaves(jax.tree.map(np.array_equal, x, y)))  # noqa: E731
    x, y = a.batch_reset(key, n), b.batch_reset(key, n)
    assert same(x, y)  # later games start as before

    ages = jax.random.randint(key, (n,), 0, new.values["learner.window.max_episode_steps"])  # as NablaPO draws them
    assert int(ages.max()) > 256
    old_t, t = np.asarray(b.with_age(y, ages).ts.t), np.asarray(a.with_age(x, ages).ts.t)
    assert not old_t.any() and t.min() == 0 and t.max() == level.params["max_timesteps"] - 1 == 255
    assert np.bincount(t // 32, minlength=8).min() > 380  # evenly spread. 512 each, but 1,000 is not a multiple of 256
    aged = a.with_age(x, ages)
    assert same(aged._replace(ts=aged.ts._replace(t=x.ts.t)), x)  # only the clock differs
    assert not np.asarray(a.truncated(aged) | a.terminated(aged)).any()
    for view in ("policy_obs", "critic_obs"):  # neither network sees the clock
        assert same(getattr(a, view)(aged), getattr(b, view)(y))
