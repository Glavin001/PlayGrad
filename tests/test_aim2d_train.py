import jax
import jax.numpy as jnp
import pytest

from playgrad.aim2d_train import Gallery, features


def test_smooth_reward_before_respawn():
    env = Gallery()
    state = env.reset(jax.random.PRNGKey(91), 0)
    delta, goal = env.policy_obs(state)
    assert goal.size == 0 and delta.shape == (2,)
    assert jnp.all(features(dict(state.scene, rng=1234, hits=12)) == delta)
    after = env.step(state, delta)
    assert after.scene["hits"] == 1
    assert float(env.reward(state, after, delta)[0]) == pytest.approx(1.)
    assert jnp.allclose(after.residual, 0., atol=1e-6)
    def reward(a):
        return env.reward(state, env.step(state, a), a)[0]
    assert jnp.dot(jax.grad(reward)(jnp.zeros(2)), delta) > 0
