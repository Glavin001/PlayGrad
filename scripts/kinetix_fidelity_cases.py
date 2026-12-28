"""Predeclared diagnostic settings and schedules. No simulator imports."""
import numpy as np

from scripts.kinetix_matrix_cases import rng
from scripts.kinetix_matrix_policy import HORIZON

FOCUS = ("l/pr", "l/h0_angrybirds", "m/h11_thrust_left_easy", "m/h15_thrustshoot",
         "s/h0_weak_thrust", "l/h4_cartpole")
CONTROLS = ("s/h4_thrust_aim", "m/h1_car_left", "l/mjc_hopper")
LEVELS = FOCUS + CONTROLS
# All choices use the original 100-episode development panel only.
CALIBRATION = [0, 2, 3, 7, 18, 23, 32, 48, 57, 64, 75, 91]
SEED = 291827
COUNT = 32
VARIANTS = ("baseline", "elliptic", "direct", "stiffer_contacts", "elliptic_direct",
            "friction_80", "friction_120", "soft_anchor", "stiff_anchor",
            "shallow_wall_margin", "deep_prism", "motor_80", "motor_120", "iterations_40")


def holdout(name):
    gen = rng(name, SEED)
    actions = np.zeros((COUNT, HORIZON, 6), dtype=np.float32)
    for i, block in enumerate([256]*12+[64]*8+[16]*8+[4]*4):
        samples = gen.uniform([-1.]*4+[0., 0.], 1., (HORIZON//block, 6))
        actions[i] = samples[np.arange(HORIZON)//block]
    return actions
