import numpy as np

from scripts.diagnose_motion import ACTIONS, Level, joint_only, mass_check, peak


def test_unconstrained_dynamics_and_projected_chains():
    with np.load("fixtures/motion.npz") as fixture:
        for name, steps in (("l/mjc_hopper", 2), ("l/mjc_walker", 2), ("m/h15_thrustshoot", 1)):
            level = Level(name)
            metrics = mass_check(level)
            assert metrics["max_relative_inertia_error"] < 1e-12
            assert metrics["max_absolute_after_carriers"] < 1e-14
            trial = joint_only(level, ACTIONS["mixed"], steps)
            assert max(peak(level, fixture[name][1], trial)) < 1e-6
