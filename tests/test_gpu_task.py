"""CPU-only NablaPO contract checks. The test double exercises step and gradient plumbing."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from nablapo.config import resolve
from nablapo.config.schema import ConfigError
from nablapo.core.windows import batched
from nablapo.tasks import registry

from playgrad.files import sha
from playgrad.gpu_task import ThrustControl, ThrustTask, load_variants


class StepDouble:
    scene = {"env_params": {"dt": 1/60, "max_timesteps": 256}, "static_env_params":{"frame_skip":2}}

    def step(self, scene, controls):
        # An arbitrary known derivative per call. This is not a physics model.
        q = scene.q.at[:, 0].add(-controls[:, 4]/24)
        return scene._replace(q=q, step=scene.step+1)


def test_batch_and_gradient_contract():
    root = Path("fixtures")
    variants = load_variants(root, sha(root / "h4.xml"))
    env = ThrustControl(StepDouble(), variants)
    ops = batched(env, {})
    state = jax.jit(env.batch_reset, static_argnums=1)(jax.random.PRNGKey(99), 4)
    action = jnp.zeros((4, 1))
    after = jax.jit(ops["step"])(state, action)
    hist, goal = ops["policy_obs"](after, state.key)
    assert hist.shape == (4, 4) and goal.shape == (4, 0)
    np.testing.assert_array_equal(after.scene.step, [1]*4)
    np.testing.assert_allclose(hist[:,0], state.residual[:,0]-.5/24, atol=1e-5)
    r, terms = ops["reward"](state, after, action)
    assert r.shape == (4,) and set(terms) == {"native"}
    np.testing.assert_array_equal(r, after.scene.reward)
    assert not ops["terminated"](after).any() and not ops["truncated"](after).any()
    assert ops["hazard_features"](after).shape == (4, 0)
    restored = ops["restore"](env.compact(after))
    np.testing.assert_array_equal(restored.scene.q, after.scene.q)
    grad = jax.jit(jax.grad(lambda a: ops["step"](state, a).residual.sum()))(action)
    np.testing.assert_allclose(grad, np.full((4, 1), -.5/24), atol=1e-5)
    ended = state._replace(scene=state.scene._replace(event=jnp.array([1, -1, 0, 0])))
    np.testing.assert_array_equal(ops["step"](ended, action).scene.step, [0, 0, 1, 1])
    expired = ended._replace(scene=ended.scene._replace(step=jnp.full((4,), 256)))
    np.testing.assert_array_equal(ops["truncated"](expired), [False, False, True, True])
    np.testing.assert_array_equal(ops["terminated"](expired), [True, True, False, False])
    np.testing.assert_array_equal(ops["step"](expired, action).scene.step, [256]*4)


def test_config_and_guard():
    if "playgrad_cuda" not in registry.names():
        registry.register("playgrad_cuda", "playgrad.gpu_task:ThrustTask")
    cfg = resolve(Path("configs/small.toml"), ["task.family=playgrad_cuda", "task.env=thrust"]).config
    assert registry.get(cfg.task.family) is ThrustTask
    assert cfg.task.fixtures == "fixtures" and cfg.learner.targets.enabled
    with pytest.raises(ConfigError, match="task.env"):
        resolve(Path("configs/small.toml"), ["task.family=playgrad_cuda"])
    with pytest.raises(RuntimeError, match="nabla_cuda"):
        ThrustTask(cfg.task).build({"batch_sizes": (4,)})
    with pytest.raises(ValueError, match="model"):
        load_variants(Path("fixtures"), "mismatched")


def test_development_probes_detect_detached_paths():
    from playgrad.probes import directional
    root = Path("fixtures")
    batch = load_variants(root, sha(root / "h4.xml"))
    row = directional(StepDouble(), batch, 4)
    assert row["passed"] and row["n"] == 100 and row["correct_sign"] == 100

    class Detached(StepDouble):
        def step(self, scene, controls):
            return super().step(scene, jax.lax.stop_gradient(controls))

    assert not directional(Detached(), batch, 1)["passed"]
