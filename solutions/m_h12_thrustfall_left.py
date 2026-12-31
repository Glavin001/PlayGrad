"""Green is a box that falls from the ceiling. Its two thrusters push only sideways, one left and one right, and nothing can lift it back up.
The goal is a ball at half height on the left, so the box must have moved that far left by the time it has fallen to the ball's height.

The fall gives the time that is left. The controller asks for the steady sideways push that covers the remaining distance in just that time, and works
it out again at every decision, so a wrong start, gravity or thruster power is corrected on the way down."""
import math

import numpy as np

PARAMS = dict(soonest=1 / 30)  # shortest time left to plan with, one decision in s, so that the push stays finite at and below the goal
WINS = .9
GREEN, GOAL = 4, 6


def time_to_fall(drop, vy, g):
    """Time until the box is `drop` lower, 0 if it is already there."""
    return (vy + math.sqrt(vy * vy + 2 * g * drop)) / g if drop > 0 else 0.


def act(t, q, v, level, memory, p):
    away = q[GOAL, :2] - q[GREEN, :2]
    left = max(p.soonest, time_to_fall(-away[1], v[GREEN, 1], -level.gravity[1]))
    push = 2 * (away[0] - v[GREEN, 0] * left) / left ** 2  # distance = speed * time + push * time^2 / 2
    u = np.zeros(6)
    for x in level.thrusters:  # each thruster gives the part of the push that lies along it
        u[x.input] = np.clip(push * math.cos(q[GREEN, 2] + x.angle) / x.acceleration, 0, 1)
    return u
