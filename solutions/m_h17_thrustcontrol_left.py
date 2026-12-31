"""Green is a box with a thruster that lifts it and one that pushes it toward the goal. A large ball on the way must be passed above, a hazard bar must be passed
below, and the two leave a corridor at about the height of the goal. Nothing in the air can brake a flight toward the goal.

So the order matters: climb to the middle of the corridor first, and push sideways only once the box is high enough to clear the ball. If the box already drifts
so fast that it would meet the ball before it has climbed, the lift stays off, and friction on the floor stops it."""
import math

import numpy as np

PARAMS = dict(speed=1.,    # wanted speed toward the goal in units/s
              stiff=4.,    # wanted climb in units/s per unit of missing height
              climb=2.,    # fastest wanted climb in units/s
              gain=10.)    # acceleration per unit/s of wrong speed
WINS = .9
GREEN, BAR, BALL, GOAL = 4, 5, 6, 7


def act(t, q, v, level, memory, p):
    half = np.max(level.body(GREEN).corners, 0)  # half width and half height of the box
    lowest = q[BALL, 1] + level.body(BALL).radius + half[1]  # the box clears the ball above this height
    highest = q[BAR, 1] - max(y for _, y in level.body(BAR).corners) - half[1]  # and the bar below this one
    height, side = (lowest + highest) / 2, np.sign(q[GOAL, 0] - q[GREEN, 0])
    x, y, vx, vy = *q[GREEN, :2], *v[GREEN, :2]
    g = -level.gravity[1]
    lift = max(x.acceleration * math.sin(x.angle) for x in level.thrusters) - g  # what full thrust leaves after the weight
    missing = max(lowest - y, 0)
    needed = (math.sqrt(max(vy * vy + 2 * lift * missing, 0)) - vy) / lift  # seconds until the box can clear the ball
    gap = (q[BALL, 0] - x) * side - level.body(BALL).radius - half[0]  # way to the side of the ball
    too_fast = missing > 0 and gap > 0 and vx * side * needed > gap
    push = np.array([0. if missing else p.gain * (side * p.speed - vx),
                     0. if too_fast else p.gain * (np.clip(p.stiff * (height - y), -p.climb, p.climb) - vy) + g])
    u = np.zeros(6)
    for x in level.thrusters:  # each thruster gives the part of the push that lies along it, and they turn with the box
        angle = q[GREEN, 2] + x.angle
        u[x.input] = np.clip((push[0] * math.cos(angle) + push[1] * math.sin(angle)) / x.acceleration, 0, 1)
    return u
