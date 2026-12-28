"""The green box drops from the top right, above the hazard. Its one thruster pushes left, so steer the fall onto the goal ball lying left of the hazard."""
import math

import numpy as np

PARAMS = dict(early=1.5)  # push this much harder than a steady push needs, so that the box is lined up before it lands
WINS = .9
GREEN, GOAL = 4, 6


def act(t, q, v, level, memory, p):
    green, goal, g = q[GREEN], q[GOAL], -level.gravity[1]
    thruster, half = level.thrusters[0], abs(level.body(GREEN).corners[0][1])
    drop = max(green[1] - goal[1] - half - level.body(GOAL).radius, 0)
    fall = (v[GREEN, 1] + math.sqrt(v[GREEN, 1] ** 2 + 2 * g * drop)) / g  # seconds until green meets the goal's top
    miss = goal[0] - green[0] - v[GREEN, 0] * fall  # where a coasting box would land, relative to the aim
    push = 2 * miss / max(fall, 1 / 30) ** 2 * p.early  # sideways acceleration that closes the miss during the fall
    along = math.cos(green[2] + thruster.angle)  # the thruster turns with the box
    return [0, 0, 0, 0, np.clip(push * along / thruster.acceleration, 0, 1), 0]
