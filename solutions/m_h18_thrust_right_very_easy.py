"""Green is a box with two equally strong thrusters, one lifts it and one pushes it right. Fly it up and right to the goal in the top right corner."""
import math

import numpy as np

PARAMS = dict(speed=2.,  # fastest wanted flight in units/s, slow enough to stop climbing before the ceiling
              near=1.5,  # wanted speed per unit of distance left, so that the flight slows down near the goal
              gain=4.)   # acceleration per unit/s of wrong speed
WINS = .9
GREEN, GOAL = 4, 5


def act(t, q, v, level, memory, p):
    away = q[GOAL, :2] - q[GREEN, :2]
    wanted = p.near * away * min(1, p.speed / (p.near * math.hypot(*away) + 1e-6))  # straight at the goal
    push = p.gain * (wanted - v[GREEN, :2]) - level.gravity  # the lift also has to carry the weight
    u = np.zeros(6)
    for x in level.thrusters:  # each thruster gives the part of the push that lies along it, and they turn with the box
        angle = q[GREEN, 2] + x.angle
        u[x.input] = np.clip((push[0] * math.cos(angle) + push[1] * math.sin(angle)) / x.acceleration, 0, 1)
    return u
