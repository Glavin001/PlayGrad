"""Green is a square that would fall into the floor. One thruster lifts it and one pushes it right, both through its middle, so it keeps its angle in free flight.
Nothing on board can push it left, but the way to the goal never leads back: right under the hazard bar, up to the height between the big hazard ball and the upper
block, across that block, and down at the far wall, where the goal lies below.

So green drifts right at a slow, steady speed, and its height is held at the middle of the opening that it is in. Lift can only fall to zero, so gravity limits how
fast a climb can be stopped. The wanted climbing speed is therefore never more than gravity can stop in the height that is left."""
import math

import numpy as np

PARAMS = dict(speed=.75,   # drift to the right in units/s. Slow leaves time to climb, and .75 arrives in about 200 of the 256 decisions
              stop=.6,     # share of the available braking (gravity on the way up, spare lift on the way down) that the wanted vertical speed counts on
              near=4.,     # 1/s, wanted vertical speed per unit of height that is missing, close to the wanted height
              push=10.)    # acceleration per unit/s of missing speed
WINS = .9
LOW, HIGH, GREEN, BAR, GOAL, BALL, LAST = 4, 5, 6, 7, 12, 13, 15  # LOW and HIGH are blocks. BAR, BALL and LAST are hazards, LAST is the ball before the goal


def edge(level, q, i, axis, side):
    """Outermost coordinate of body i along an axis, side is 1 or -1. Fixed bodies are not turned, green is taken as turned."""
    b, (c, s) = level.body(i), (math.cos(q[i, 2]), math.sin(q[i, 2]))
    if b.circle:
        return q[i, axis] + side * b.radius
    return q[i, axis] + side * max(side * (a * c - o * s if axis == 0 else a * s + o * c) for a, o in b.corners)


def act(t, q, v, level, memory, p):
    left = edge(level, q, GREEN, 0, -1)
    if left < edge(level, q, BAR, 0, 1):
        height = (edge(level, q, LOW, 1, 1) + edge(level, q, BAR, 1, -1)) / 2
    elif left < max(edge(level, q, HIGH, 0, 1), edge(level, q, LAST, 0, 1)):
        height = (edge(level, q, HIGH, 1, 1) + edge(level, q, BALL, 1, -1)) / 2
    else:
        height = q[GOAL, 1]

    gravity = -level.gravity[1]
    lift = max(f.acceleration for f in level.thrusters)
    miss = height - q[GREEN, 1]
    brake = p.stop * (gravity if miss > 0 else lift - gravity)
    climb = math.copysign(min(p.near * abs(miss), math.sqrt(2 * brake * abs(miss))), miss)
    speed = p.speed if q[GREEN, 0] < q[GOAL, 0] else 0.  # pushed against the far wall, green would hang there by friction, above the goal
    push = p.push * (np.array([speed, climb]) - v[GREEN, :2]) + [0, gravity]
    u = np.zeros(6)
    for f in level.thrusters:
        u[f.input] = push @ [math.cos(q[GREEN, 2] + f.angle), math.sin(q[GREEN, 2] + f.angle)] / f.acceleration
    return u
