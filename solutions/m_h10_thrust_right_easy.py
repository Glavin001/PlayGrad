"""Green is a box with a thruster that lifts it and one that pushes it right. Fly it up and right to the goal near the ceiling. Nothing can brake a sideways
flight, so the climb follows the sideways speed that the box already has: it must reach the goal's height just when it reaches the goal's side."""
import math

import numpy as np

PARAMS = dict(speed=1.1,  # wanted speed to the right in units/s
              climb=4.,   # fastest wanted climb in units/s
              gain=8.)    # acceleration per unit/s of wrong speed
WINS = .9
GREEN, GOAL = 4, 5


def act(t, q, v, level, memory, p):
    away = q[GOAL, :2] - q[GREEN, :2]
    left = max(away[0], .1) / max(v[GREEN, 0], .5 * p.speed)  # seconds until the box is under or above the goal
    wanted = np.array([p.speed * np.sign(away[0]), np.clip(away[1] / left, -p.climb, p.climb)])
    push = p.gain * (wanted - v[GREEN, :2]) - level.gravity  # the lift also has to carry the weight
    u = np.zeros(6)
    for x in level.thrusters:  # each thruster gives the part of the push that lies along it, and they turn with the box
        angle = q[GREEN, 2] + x.angle
        u[x.input] = np.clip((push[0] * math.cos(angle) + push[1] * math.sin(angle)) / x.acceleration, 0, 1)
    return u
