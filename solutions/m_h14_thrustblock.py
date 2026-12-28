"""Green is a ball that falls straight down, and nothing can steer it. The goal is a box on the floor, off to the right, with one thruster that pushes it left and
one that pushes it right. The floor is a hazard, so the box must be under the ball before the ball gets there.

The box goes toward the spot below the ball as fast as it can and still stop there, then waits for the ball to land on it."""
import math

import numpy as np

PARAMS = dict(brake=8.,  # deceleration to plan the stop with, in units/s^2: less than thruster and floor friction give together
              settle=.1)  # seconds in which to correct a wrong speed
WINS = .9
GOAL, GREEN = 4, 6


def act(t, q, v, level, memory, p):
    away = q[GREEN, 0] - q[GOAL, 0]
    wanted = math.copysign(min(math.sqrt(2 * p.brake * abs(away)), abs(away) / p.settle), away)  # gentle at the end, so that it does not chatter
    push = (wanted + v[GREEN, 0] - v[GOAL, 0]) / p.settle
    u = np.zeros(6)
    for x in level.thrusters:  # each thruster gives the part of the push that lies along it
        u[x.input] = np.clip(push * math.cos(q[GOAL, 2] + x.angle) / x.acceleration, 0, 1)
    return u
