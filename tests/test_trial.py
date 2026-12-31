"""The trial-and-error direction points where the average payoff grows, also where the payoff jumps and its slope says nothing."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad.stability import arms
from playgrad.stability.trial import signal

SIGMA = .8


def average(payoff, slope, mean, n=400_000):
    """One decision, payoff at its end. Returns (trial direction, slope direction), both of J, for channel 0."""
    noise = SIGMA * jax.random.normal(jax.random.PRNGKey(0), (1, n, 2))
    a = mean + noise[..., 0]
    flat = lambda x: jnp.full((1, n), x)  # noqa: E731
    outs = dict(r=payoff(a), term=flat(True), done=flat(True), v2=flat(0.), a_noise=noise)
    slopes = -jnp.stack([slope(a), jnp.zeros_like(a)], -1)
    g = -signal(slopes, outs, flat(float(payoff(a).mean())), .995, .9)
    assert not np.asarray(g[..., 1]).any()  # a channel that does nothing gets no push
    return float(g[..., 0].mean()) / SIGMA ** 2, float(-slopes[..., 0].mean())


@pytest.mark.parametrize("mean", [-.5, .3])
def test_agrees_with_the_slope_on_a_smooth_payoff(mean):
    trial, slope = average(lambda a: -(a - 1) ** 2, lambda a: -2 * (a - 1), mean)
    assert np.isclose(trial, -2 * (mean - 1), rtol=.03) and np.isclose(slope, trial, rtol=.03)


def test_sees_a_jump_that_slopes_miss():
    """The payoff falls gently and jumps up at 1. The average grows with the mean, every slope says the opposite."""
    trial, slope = average(lambda a: -.1 * a + (a > 1), lambda a: jnp.full_like(a, -.1), .3)
    exact = -.1 + np.exp(-.5 * (.7 / SIGMA) ** 2) / (SIGMA * np.sqrt(2 * np.pi))
    assert np.isclose(trial, exact, rtol=.03) and trial > .2 and np.isclose(slope, -.1)


def test_the_arms_differ_in_one_thing():
    base, capless, trial = (arms.ARMS[f"demo-starts-ppo-{x}"] for x in ("settings", "uncapped", "trial"))
    assert capless.patches == base.patches and capless.overrides == (*base.overrides, "learner.targets.action_bound=3.0")
    assert trial.overrides == capless.overrides and trial.patches[arms.TARGETS] == capless.patches[arms.TARGETS]
