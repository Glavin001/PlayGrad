"""Walk upright to the goal, then bow into it.

The two legs move like scissors, half a stride apart. Within one leg the hip and the knee follow a circle, with the knee a little ahead of the hip: the knee is
bent and the toe up while the foot swings forward, and the leg is long while the foot pushes back. The phase of the stride is read from the four joint angles,
and each motor aims at the point of the circle that lies a fixed step ahead. So a leg that is held up holds up the stride, and a pushed walker carries on from
the pose it has. There is no clock, and the only memory is whether it bows. The feet get to the wall before the green trunk does, so close to it both knees
bend forward and the trunk folds down over them, which brings its tip to the goal. The trunk stays off the floor unless the walker falls, so the same act also
wins l/mjc_walker, where the floor is a hazard.
"""
import math

import numpy as np

PARAMS = dict(
    hip=(0., .65), knee=(.3, .6),  # middle and swing of the joints, in radians. Positive lifts the thigh forward and the toe up. The joints stop at .79
    lag=1.2,                       # how far the knee runs ahead of the hip, in radians of phase
    step=1.2,                      # how far the wanted phase runs ahead of the real one. Less, and it can stall. Much more, and the stride gets lost
    gain=50.,                      # motor speed per radian of angle error, 1/s
    near=.45, far=.7,              # bow when the middle of the feet is this near to the goal, and walk again when it has slipped back this far
    bow=.78)                       # bend of all joints in the bow. The bow leaves the feet where they are, and its tip reaches about .45 ahead of them
WINS = .9  # the rare losses are falls on the back, after a rough opening or a push from the wall. It cannot get up from there
TRUNK, FEET, TOP, LIMIT = 11, [7, 9], 18., .78
LEGS = ((5, 6, 0, 1, 1), (4, 10, 2, 3, -1))  # thigh, shin, hip input, knee input, and the side of the scissors


def act(t, q, v, level, memory, p):
    bends = [(q[thigh, 2] - q[TRUNK, 2], q[shin, 2] - q[thigh, 2]) for thigh, shin, *_ in LEGS]
    goal = level.of("goal")[0]
    gap = goal.start[0] + min(c[0] for c in goal.corners) - q[FEET, 0].mean()
    # hip = middle + swing cos(phase), knee = middle + swing cos(phase + lag). Undo this for both legs and add them up
    x = y = 0
    for (hip, knee), (*_, side) in zip(bends, LEGS):
        a, b = (hip - p.hip[0]) / p.hip[1], (knee - p.knee[0]) / p.knee[1]
        x += side * a
        y += side * (a * math.cos(p.lag) - b) / math.sin(p.lag)
    phase = math.atan2(y, x) + p.step
    memory["bow"] = gap < (p.far if memory.get("bow") else p.near)
    u = np.zeros(6)
    for (hip, knee), (_, _, hip_input, knee_input, side) in zip(bends, LEGS):
        to_hip = p.hip[0] + side * p.hip[1] * math.cos(phase)
        to_knee = p.knee[0] + side * p.knee[1] * math.cos(phase + p.lag)
        if memory["bow"]:
            to_hip = to_knee = p.bow
        u[hip_input] = -p.gain * (min(max(to_hip, -LIMIT), LIMIT) - hip) / TOP  # the hip motors are drawn the other way round
        u[knee_input] = p.gain * (min(max(to_knee, -LIMIT), LIMIT) - knee) / TOP
    return np.clip(u, -1, 1)
