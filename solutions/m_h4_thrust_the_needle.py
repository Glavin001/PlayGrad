"""Green is a box that falls onto a hazard floor and has no input. The goal is an upright plate that starts lower on the right and falls as fast,
so the two can only meet once the plate stands on the floor and green comes down on it. Its one thruster pushes it left, and nothing pushes it back.

The landing takes most of the plate's speed away, so it should be under green by then. The controller works out how long the plate still falls and holds
the speed that covers the remaining distance in just that time. After the landing it pushes on while the plate is still short of green."""
import math

import numpy as np

PARAMS = dict(soonest=1 / 30,  # shortest time left to plan with, one decision in s, so that the wanted speed stays finite after the landing
              react=1 / 30)    # time in which the push should correct a wrong speed, in s
WINS = .9
FLOOR, GREEN, GOAL = 0, 4, 5


def half_height(body):
    return max(y for _, y in body.corners)


def time_to_fall(drop, vy, g):
    """Time until the plate is `drop` lower, 0 if it is already there."""
    return (vy + math.sqrt(vy * vy + 2 * g * drop)) / g if drop > 0 else 0.


def act(t, q, v, level, memory, p):
    standing = q[FLOOR, 1] + half_height(level.body(FLOOR)) + half_height(level.body(GOAL))  # height of the plate's centre on the floor
    left = max(p.soonest, time_to_fall(q[GOAL, 1] - standing, v[GOAL, 1], -level.gravity[1]))
    there = q[GREEN, 0] + v[GREEN, 0] * left  # green only falls, so this is where it comes down
    push = ((there - q[GOAL, 0]) / left - v[GOAL, 0]) / p.react
    u = np.zeros(6)
    for x in level.thrusters:
        u[x.input] = np.clip(push * math.cos(q[GOAL, 2] + x.angle) / x.acceleration, 0, 1)
    return u
