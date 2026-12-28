"""The green ball falls at the top left and its thruster points right. Push it across the hazard box during the fall, so that it comes down on the goal ball behind."""
import math

import numpy as np

PARAMS = dict(early=2.)  # push this much harder than a steady push needs: speed gained early in the fall carries further, and the hazard is on the way
# Four varied cases cannot be won: openings of 5 to 8 random decisions waste so much push that even full thrust from then on clips the hazard's corner.
# Giving up the jump does not save them either. The ball already drifts right, the thruster cannot brake before the ball has rolled a quarter turn
# (0.4 units), and it lands within 0.3 units of the hazard.
WINS = .75
GREEN, GOAL = 5, 6


def act(t, q, v, level, memory, p):
    green, goal, g = q[GREEN], q[GOAL], -level.gravity[1]
    thruster = level.thrusters[0]
    drop = max(green[1] - goal[1] - level.body(GREEN).radius - level.body(GOAL).radius, 0)
    fall = (v[GREEN, 1] + math.sqrt(v[GREEN, 1] ** 2 + 2 * g * drop)) / g  # seconds until green is down at the goal's top
    miss = goal[0] - green[0] - v[GREEN, 0] * fall  # where a coasting ball would land, relative to the aim
    push = 2 * miss / max(fall, 1 / 30) ** 2 * p.early  # sideways acceleration that closes the miss during the fall
    along = math.cos(green[2] + thruster.angle)  # the thruster turns with the ball
    return [0, 0, 0, 0, np.clip(push * along / thruster.acceleration, 0, 1), 0]
