import numpy as np
import pytest

from playgrad.files import read
from playgrad.motion import ACTIONS
from scripts.kinetix_fidelity import ELIGIBLE, local_model, metrics
from scripts.kinetix_fidelity_cases import COUNT, FOCUS, LEVELS, holdout
from scripts.kinetix_matrix_policy import schedules


def test_calibration_disjoint_and_reproducible():
    r = read("reports/kinetix_fidelity.json")
    assert r["selected"] == min(ELIGIBLE, key=r["averages"].get)
    assert set(r["holdout"]) == set(LEVELS)
    assert set(r["calibration"]) == set(FOCUS)
    for name in LEVELS:
        actions = holdout(name)
        np.testing.assert_array_equal(actions, holdout(name))
        scripts = {row.tobytes() for row in schedules(name)}
        assert all(row.tobytes() not in scripts for row in actions)
        assert r["holdout"][name]["baseline"]["paired_samples"] == COUNT


def test_variations_do_not_modify_shared_level():
    name = "l/h4_cartpole"
    other = local_model(name, "friction_80")
    direct = local_model(name, "elliptic_direct")
    original = local_model(name, "baseline")
    np.testing.assert_allclose(original.model.pair_friction[:, :2], .4*np.sqrt(2))
    np.testing.assert_allclose(other.model.pair_friction[:, :2], original.model.pair_friction[:, :2]*.8)
    assert np.all(original.model.pair_solref > 0) and np.all(direct.model.pair_solref < 0)
    assert original.model.opt.cone != direct.model.opt.cone
    assert original.xml == direct.xml
    with pytest.raises(ValueError):
        local_model(name, "unknown")


def test_cartpole_wheel_torque_ratio():
    level = local_model("l/h4_cartpole", "baseline")
    u = np.array(ACTIONS["mixed"])
    q, v = map(np.array, (level.reset()["q"], level.reset()["v"]))
    tau = level.controls(q, v, u).reshape(-1, 3)[:, 2]
    assert tau.sum() == pytest.approx(0)
    # Same requested angular speed. Wheel radii and powers differ.
    inv = {i:level.bodies[i]["inverse_inertia"] for i in [4, 12, 13]}
    expected = (1.75 / 1.7)*(inv[4]+inv[13])/(inv[4]+inv[12])
    assert tau[level.slots[12]]/tau[level.slots[13]] == pytest.approx(expected)
    np.testing.assert_allclose(local_model("l/h4_cartpole", "motor_80").controls(q, v, u),
                               level.controls(q, v, u)*.8)


def test_valid_prefix_and_disagreement_are_separate():
    history = np.full((2, 3, 1, 6), 5.)
    history[0, 1:] = 100
    history[1, 2:] = 100
    sample = np.array([1, 3]), np.array([1, 0]), history, None
    row = metrics(sample, np.zeros((2, 3, 1, 2)), np.array([3, 2]), np.array([False, True]), 3)
    assert row["rmse"] == 1 and row["overlap_decisions"] == 3
    assert row["success_rate_delta"] == 0 and row["discordant"] == 2
