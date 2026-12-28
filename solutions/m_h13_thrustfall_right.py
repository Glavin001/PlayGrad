"""Green is a box that can only push itself left or right while it falls past the goal. Push it sideways until its free fall leads onto the goal, then let it fall."""
import math

import numpy as np

PARAMS = dict(settle=.1)  # seconds in which to correct a wrong sideways speed. Short, because a push helps most early in the fall
# 13 of 16. The openings of 6, 7 and 8 random decisions use up a third of the fall, and then even full thrust to the right from the first free decision
# passes below the goal, in both games. From the floor the box could only climb standing on its end, which takes a lucky tumble.
WINS = .8
GREEN, GOAL = 4, 7


def act(t, q, v, level, memory, p):
    away, g = q[GOAL, :2] - q[GREEN, :2], -level.gravity[1]
    fall = (v[GREEN, 1] + math.sqrt(max(v[GREEN, 1] ** 2 - 2 * g * away[1], 0))) / g  # seconds until green is as low as the goal
    push = (away[0] / max(fall, p.settle) - v[GREEN, 0]) / p.settle  # sideways acceleration toward the speed that gets there just in time
    u = np.zeros(6)
    for x in level.thrusters:  # one thruster pushes left and the other right
        u[x.input] = np.clip(push * math.cos(q[GREEN, 2] + x.angle) / x.acceleration, 0, 1)
    return u
