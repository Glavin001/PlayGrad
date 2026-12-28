"""Centered observations: constants become 0, and the trained actor still takes the original observation."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nablapo.nets import actor as nets
from playgrad.engine import Engine
from playgrad.inputs import guard
from playgrad.levels import Level
from playgrad.stability.arms import ARMS
from playgrad.transfer import CENTERED_FAMILY, CenteredTask, EngineTask, overrides, raw_mean, resolved_transfer
from nablapo.config import resolve
from scripts.official_nabla import CONFIG, ROOT


@pytest.mark.parametrize("scene", ["l/h4_cartpole", "l/mjc_half_cheetah"])
def test_centered_task(scene, recwarn):
    level = Level(scene)
    engine = object.__new__(Engine)  # observations only, no physics step
    engine.level, engine.model, engine.scene, engine.initial = level, level.model, level.scene, level.reset()
    engine.info = dict(engine="forest", key="stub", built=False, com_words=0)
    engine.products = jnp.zeros(level.model.npair, jnp.int32)
    base = resolved_transfer(scene)[0]
    result = resolve(ROOT / CONFIG, [*overrides(scene), *ARMS["centered-inputs"].overrides])
    assert {k for k in base.values if base.values[k] != result.values[k]} == {"task.family"}

    built = {}
    for cls, cfg in ((EngineTask, base.config), (CenteredTask, result.config)):
        task = cls(cfg.task)
        task.__dict__["physics"] = engine
        built[cls] = task.build({"batch_sizes": [4]}), cfg, task
    with pytest.warns(UserWarning, match="distorted"):
        assert guard(*built[EngineTask])["ratio"] > 1
    report = guard(*built[CenteredTask], strict=True)
    assert built[CenteredTask][0].env.cfg.family == CENTERED_FAMILY
    assert report["copies_rounded"] and report["never_change_and_rounded"] == 0 and report["ratio"] < .01

    raw, env = built[EngineTask][0].env, built[CenteredTask][0].env
    k = jax.random.split(jax.random.PRNGKey(1), 3)
    state = raw.batch_reset(k[0], 64)
    ts = state.ts
    state = state._replace(ts=ts._replace(qpos=ts.qpos + .3 * jax.random.normal(k[1], ts.qpos.shape),
                                          qvel=ts.qvel + .3 * jax.random.normal(k[2], ts.qvel.shape)))
    x, y = raw.policy_obs(state)[0], env.policy_obs(state)[0]
    np.testing.assert_array_equal(y, env.critic_obs(state))  # both networks share one normalizer
    np.testing.assert_allclose(y + env.reference, x, atol=1e-5)
    # Fold the shift into the normalizer: the same actions from the original observation.
    spec = nets.ActorSpec("mlp", x.shape[1], 0, raw.nu, (64, 64), 0, activation="silu", input_norm=True)
    p = nets.init(k[0], spec)
    p["net"][-1] = (p["net"][-1][0] * 100, p["net"][-1][1])  # actions of ordinary size
    apply = nets.make(spec)[0]
    mean, var = y.mean(0), y.var(0)
    a = apply({**p, "obs_norm": (mean, var)}, y, y[:, :0])
    b = apply({**p, "obs_norm": (raw_mean(mean, env.reference), var)}, x, x[:, :0])
    assert float(jnp.abs(a).mean()) > .1
    np.testing.assert_allclose(a, b, atol=2e-3)
