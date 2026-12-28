"""Check the exact direct actor branch on CPU. The step double is only a derivative probe."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core.critic import init_norm
from nablapo.core.windows import clip_rows_to_median, make_window
from nablapo.tasks.api import Built, SamplerSpace

from playgrad import shac
from playgrad.files import read, sha
from playgrad.gpu_task import ThrustControl, ThrustTask, load_variants
from playgrad.inference import load


class Double:
    def __init__(self, detach=False):
        self.detach = detach
        self.scene = {
            "env_params": {"dt": 1 / 60, "max_timesteps": 5},
            "static_env_params": {"frame_skip": 2},
        }

    def step(self, state, controls):
        x = -0.2 * controls[:, 4]
        if self.detach:
            x = jax.lax.stop_gradient(x)
        q = state.q.at[:, 0].add(x)
        event = (jnp.arange(x.shape[0]) == 0).astype(jnp.int32)
        return state._replace(step=state.step + 1, q=q, event=event, reward=-x)


def control(detach=False):
    states = load_variants(Path("fixtures"), sha("fixtures/h4.xml"))
    return ThrustControl(Double(detach), states)


def test_shac_config_and_clip():
    learner = shac.config().learner
    assert not learner.targets.enabled and learner.num_envs == 32
    assert learner.window.horizon == 4 and learner.window.truncation_value == "next"
    assert not learner.window.restart_value and learner.optim.global_clip == 1
    k = learner.window.cot_clip
    a = jnp.ones((3, 1))
    w = jnp.array([1.0, 2.0, 100.0])

    def loss(x):
        return clip_rows_to_median(x, k)[:, 0] @ w

    np.testing.assert_allclose(loss(a), 103.0)
    np.testing.assert_allclose(jax.grad(loss)(a)[:, 0], [1.0, 2.0, 6.0])


def test_reward_and_critic_gradients():
    learner = shac.config().learner
    cfg = replace(learner.window, horizon=1, act_noise=0.0, cot_clip=0.0)
    key = jax.random.PRNGKey(7)

    def actor(theta, x, goal):
        return jnp.full((x.shape[0], 1), theta)

    def critic(weight, x):
        return weight * x[:, 0]

    def run(detach, weight):
        env = control(detach)
        s = env.batch_reset(key, 3)
        scene = s.scene._replace(
            q=jnp.zeros_like(s.scene.q).at[:, 0].set(1.0),
            v=jnp.zeros_like(s.scene.v),
            step=jnp.array([0, 4, 0]),
        )
        s = s._replace(scene=scene, residual=jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0]), (3, 1)))
        f = make_window(env, cfg, learner.gamma, (actor, None, None), critic, eps=0.0)
        return jax.value_and_grad(f, has_aux=True)(0.0, weight, init_norm(4), s, s, key, {})

    # The same step reaches x=.9 for all three rows. Only timeout and continuing
    # rows bootstrap with V=.9. The first row ends on a true event.
    (loss, (_, rows)), g = run(False, 1.0)
    np.testing.assert_array_equal(rows["term"], [[True, False, False]])
    np.testing.assert_array_equal(rows["done"], [[True, True, False]])
    gamma = learner.gamma
    reward = 0.1
    np.testing.assert_allclose(loss, -reward - gamma * 0.9 * 2 / 3, rtol=1e-6)
    dr = 0.1
    np.testing.assert_allclose(g, -dr + gamma * 0.1 * 2 / 3, rtol=1e-6)
    np.testing.assert_allclose(run(False, 0.0)[1], -dr, rtol=1e-6)
    np.testing.assert_allclose(run(True, 1.0)[1], 0.0)


def test_direct_train_resume(tmp_path, monkeypatch):
    def build(self, ctx):
        return Built(
            control(),
            SamplerSpace("env", 0),
            {"physics": {"backend": "test_double"}},
            tuple(ctx["batch_sizes"]),
        )

    monkeypatch.setattr(ThrustTask, "build", build)
    report = shac.train(90, tmp_path, updates=2)
    assert report["transitions"] == 2 * 32 * 4
    assert report["actor_change_after_resume"] > 0
    assert read(tmp_path / "resume.json")["final_update"] == 2
    assert report == read(tmp_path / "training.json")
    for i in range(3):
        assert np.isfinite(load(tmp_path, i)([1, 2, 0, 0])).all()
