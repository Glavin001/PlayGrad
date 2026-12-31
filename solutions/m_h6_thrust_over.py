"""Green is a ball with one thruster that lifts it and one that pushes it right. Between it and the goal ball lies a hazard ball.
Climb to a safe height, fly over the hazard, then sink onto the goal. The sideways flight cannot be braked while the ball is upright, so the ball only gains
speed to the right as far as the climb is ahead of the hazard."""
import math

import numpy as np

PARAMS = dict(room=.35,   # free space between green and the hazard when passing over it
              speed=1.5,  # wanted speed to the right in units/s
              climb=3.,   # fastest wanted climb or descent in units/s
              rise=5.,    # wanted climb per unit of missing height, in 1/s
              gain=10.)   # acceleration per unit/s of wrong speed
# Openings of 7 and 8 random decisions cannot be won: they leave the ball upright, just in front of the hazard and flying right at 3.1 units/s. Neither
# thruster can brake that, and even full lift alone from then on (the highest possible path) hits the hazard, in both games.
WINS = .85
GREEN, HAZARD, GOAL = 6, 7, 8


def act(t, q, v, level, memory, p):
    green, hazard, goal = q[GREEN, :2], q[HAZARD, :2], q[GOAL, :2]
    reach = level.body(GREEN).radius + level.body(HAZARD).radius
    over = hazard[1] + reach + p.room  # safe height for the centre of green
    past = green[0] > hazard[0] + reach / 2 and goal[0] > hazard[0]
    height = goal[1] if past else over
    before = hazard[0] - reach - green[0]  # sideways way left until green could touch the hazard
    climb = max(over - p.room / 2 - green[1], 0) / p.climb  # seconds until green is high enough
    side = p.speed if past or climb == 0 else np.clip(before / (climb + .2), -p.speed, p.speed)
    wanted = np.array([side, np.clip(p.rise * (height - green[1]), -p.climb, p.climb)])
    push = p.gain * (wanted - v[GREEN, :2]) - level.gravity  # the lift also has to carry the weight
    u = np.zeros(6)
    for x in level.thrusters:  # each thruster gives the part of the push that lies along it, and they turn with the ball
        angle = q[GREEN, 2] + x.angle
        u[x.input] = np.clip((push[0] * math.cos(angle) + push[1] * math.sin(angle)) / x.acceleration, 0, 1)
    return u
