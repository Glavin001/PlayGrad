"""EXPERIMENTAL. NablaPO's improvement direction from trial and error, as in PPO, in place of slopes through the physics.

Everything after it stays NablaPO's: the size of the step, the targets, the fit. Everything before it too: the same window, noise, rewards and critic.
"""
import jax.numpy as jnp

from nablapo.core.critic import td_lambda


def signal(slopes, outs, values, gamma, lam):
    """The gradient of -J for every action (H, n, nu), like `slopes`, up to one factor, which NablaPO's step size removes.

    An action is as good as its return (TD(lambda), the critic's own target) minus the critic's value of the state before it. It moves the policy towards the
    noise it was played with if that is positive, else away. The slopes say only which channels do anything in this level, so the others get no random push.
    """
    advantage = td_lambda(outs["r"], outs["term"], outs["done"], outs["v2"], gamma, lam) - values
    used = jnp.any(jnp.isfinite(slopes) & (slopes != 0), (0, 1))
    return -advantage[..., None] * outs["a_noise"] * used
