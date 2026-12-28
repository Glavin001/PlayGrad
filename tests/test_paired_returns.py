import numpy as np
import pytest

from scripts.paired_returns import episode, order, split


def test_short_and_tail_match_direct_sums():
    r = np.random.default_rng(0).normal(size=23)
    short, tail = split(r)
    for t in range(23):
        w = .99 ** np.arange(23 - t) * r[t:]
        np.testing.assert_allclose([short[t], tail[t]], [w[:8].sum(), w[8:].sum()], atol=1e-12)


def test_short_episode_has_no_tail():
    short, tail = split([0., 0., 1.])
    np.testing.assert_allclose(short, [.99 ** 2, .99, 1.])
    np.testing.assert_allclose(tail, 0., atol=1e-15)


def test_terminal_boundary():
    # The goal reward is the eighth reward of decision 1 and outside the window of decision 0.
    short, tail = split([0.] * 8 + [1.])
    np.testing.assert_allclose([short[0], short[1], tail[0], tail[1]], [0., .99 ** 7, .99 ** 8, 0.], atol=1e-15)


def test_zero_prefix_ties_a_goal_with_a_hazard():
    goal, hazard = episode([0.] * 20 + [1.], "goal", 1.), episode([0.] * 20 + [-1.], "hazard", -1.)
    assert order(goal["short"], hazard["short"]) == 0 and order(goal["complete"], hazard["complete"]) == -1
    assert not goal["censored"] and episode([0.] * 9, "timeout", 0.)["censored"]


def test_a_wrong_score_is_refused():
    with pytest.raises(ValueError, match="add up"):
        episode([0., 1.], "goal", 0.)
