import numpy as np

from scripts.efficiency import curve_share, milestones


def test_milestones():
    d = np.arange(11) * 1e6
    assert milestones(d, np.zeros(11)) == (None, None)
    w = np.zeros(11); w[1] = 1; w[4:] = 1  # noqa: E702
    assert milestones(d, w) == (1e6, 4e6)  # a lucky win does not count as sustained
    w = np.zeros(11); w[8:] = 1  # noqa: E702
    assert milestones(d, w) == (8e6, None)  # too late to be confirmed


def test_curve_share_does_not_depend_on_how_often_we_save():
    fine, coarse = np.arange(0, 21), np.array([0, 5, 10, 20])
    assert np.isclose(curve_share(fine, fine >= 10, 20), curve_share(coarse, coarse >= 10, 20))
    assert curve_share(np.array([0, 10, 40]), [0, 1, 1], 20) == .5
