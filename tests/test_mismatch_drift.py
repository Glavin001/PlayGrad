import jax
import jax.numpy as jnp

from scripts.mismatch_drift import ARMS, drift


def test_only_the_mismatch_moves_a_policy_with_no_signal():
    k = jax.random.split(jax.random.PRNGKey(0), 3)
    # Small last weights keep every action inside the box, so the target is exactly the policy's own action.
    net = [(jax.random.normal(k[0], (12, 16)) * .1, jnp.zeros(16)), (jax.random.normal(k[1], (16, 2)) * .01, jnp.zeros(2))]
    # Ten constant features that bfloat16 cannot represent, and two that vary.
    obs = jnp.concatenate([jnp.full((64, 10), 1.003), jax.random.normal(k[2], (64, 2))], 1)
    norm = jnp.concatenate([jnp.full(10, 1.003), jnp.zeros(2)]), jnp.concatenate([jnp.zeros(10), jnp.ones(2)])
    end = {n: drift(net, norm, obs, *ARMS[n], updates=20, batch=64)[-1] for n in list(ARMS)[:3]}
    for name in ("exact", "rounded everywhere"):
        assert end[name][0] == 0 and end[name][1] == 0 and end[name][2] == 0
    assert end["rounded copies"][0] > 1e-3
