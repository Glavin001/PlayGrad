import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from playgrad import checks, fixtures, runtime
from playgrad.files import read, inventory
from playgrad.nabla import Control
from playgrad.physics import event, load, xml


def test_sources():
    manifest = inventory()
    assert not manifest["extra"]
    assert {g["game_id"] for g in manifest["player1"] if g["variant"] == "continuous_initialization"} == {
        "base_3d_aim", "base_3d_movement", "base_3d_drive"}
    assert read("fixtures/hashes.json") == fixtures.hashes(fixtures.Path("fixtures"))
    for level in manifest["kinetix"]:
        scene = load(level)
        s = scene["env_state"]
        assert len(s["polygon"]) == scene["static_env_params"]["num_polygons"]
    assert xml(load()) == fixtures.Path("fixtures/h4.xml").read_text()


def test_backend_and_inputs():
    with pytest.raises(RuntimeError, match="nabla_cuda"):
        runtime.reset(runtime.THRUST, backend="nabla_cuda")
    with pytest.raises(ValueError):
        runtime.step(runtime.AIM, runtime.reset(runtime.AIM), [1001, 0, 1])
    assert event([(1, 2), (3, 1)]) == -1
    sim = runtime.thrust()
    s = sim.reset()
    assert sim.step(s, [-1]*6) == sim.step(s, [0]*6)
    assert sim.step(s, [1, 0, 0, 0, 0, 1]) == sim.step(s, [0]*6)


@pytest.mark.parametrize("name", ["aim", "thrust"])
def test_actor_and_gradient(name):
    env = Control(name)
    state = env.reset(jax.random.PRNGKey(123), 0)
    altered = state._replace(key=jax.random.PRNGKey(33), scene=None, ep=99, index=100)
    assert np.array_equal(env.policy_obs(state)[0], env.policy_obs(altered)[0])
    assert env.policy_obs(state)[1].shape == (0,)
    assert env.hazard_features(state).shape == (0,)
    assert not env.terminated(state)
    assert env.terminated(env.step(state, env.action_origin))
    states = env.batch_reset(jax.random.PRNGKey(10), 8)
    np.testing.assert_array_equal(env.restore(env.compact(states)).residual, states.residual)
    def objective(a):
        return env.reward(state, env.step(state, a), a)[0]
    ad = jax.grad(objective)(env.action_origin)
    h = .001
    fd = [(objective(x*h)-objective(-x*h))/(2*h) for x in jnp.eye(env.action_dim)]
    np.testing.assert_allclose(ad, fd, atol=2e-4)
    assert np.linalg.norm(ad) > 0


def test_nablapo_returns_and_targets():
    from nablapo.core.critic import td_lambda
    from nablapo.core import targets
    from nablapo.core.config import TargetConfig
    r = jnp.array([[1., 1.], [2., 2.]])
    terminal = jnp.array([[False, False], [True, False]])
    done = terminal.at[1, 1].set(True)
    values = td_lambda(r, terminal, done, jnp.ones_like(r)*4, .5, 1.)
    np.testing.assert_allclose(values, [[2, 3], [2, 4]])
    cfg = TargetConfig(step_rms=.1, step_floor=1., clip=0., action_bound=1., batch=2, windows=1, steps=1)
    opt = optax.sgd(.01)
    weights = jnp.zeros(1)
    buf = targets.init_buffer(cfg, 1, 2, 1, 0, 1, opt.init(weights))
    update = targets.make_update(cfg, 1, 2, 0., 1, jnp.ones(1), lambda p,h,g: p*h, opt)
    outs = dict(hist=jnp.ones((1,2,1), jnp.bfloat16), goal=jnp.empty((1,2,0), jnp.bfloat16), a_pi=jnp.array([[[.98],[.3]]]))
    _, buf, _, _ = update(weights, buf, jnp.array([[[-2.],[2.]]]), outs, jax.random.PRNGKey(1))
    np.testing.assert_allclose(buf["tgt"].ravel(), [1., .2], atol=1e-6)


def test_reference_cases():
    player = read("fixtures/player.json")
    checks.compare_aim(player["base_3d_aim"])
    checks.compare_craft(player["base_2d_ui_crafting"])
    checks.compare_physics()
