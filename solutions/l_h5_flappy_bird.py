"""Green is a ball. One thruster lifts it and one pushes it right, both through its middle, so it never turns in free flight. Nothing on board can push it left or down.

The way leads over the first pipe and under the second one, which hangs from the ceiling. The floor and the pipes are hazards. Green has to fall .76 units while it drifts only
.55 to the right, and only gravity pulls it down. So it drifts slowly and passes the first pipe in the middle of the opening above it: a long fall is steep where it matters.
It starts to fall as soon as a free fall from its present position and speed clears the pipe's upper right corner, and is caught in the middle of the opening below the second pipe.
Behind that pipe it climbs to the height of the goal, and the drift takes it there."""
import math

import numpy as np

PARAMS = dict(speed=.6,    # drift to the right in units/s. Slow makes the fall between the pipes steep, and .6 still arrives in about 170 of the 256 decisions
              room=.1,     # free space in units between green and the corner that it falls past
              stop=.6,     # share of the available braking (gravity on the way up, spare lift on the way down) that the wanted vertical speed counts on
              near=4.,     # 1/s, wanted vertical speed per unit of height that is missing, close to the wanted height
              push=10.)    # acceleration per unit/s of missing speed
WINS = .9
FLOOR, CEILING, FIRST, SECOND, GOAL, GREEN = 0, 3, 4, 5, 7, 12  # FLOOR, FIRST and SECOND are hazards, SECOND is the lower part of the hanging pipe


def edge(level, q, i, axis, side):
    """Outermost coordinate of the unturned block i along an axis, side is 1 or -1."""
    return q[i, axis] + side * max(side * corner[axis] for corner in level.body(i).corners)


def falls_past(corner, place, speed, gravity, reach):
    """Would a free fall from here pass the corner on its right side, with green's middle never closer to it than reach?"""
    t = np.linspace(0, 1.5, 151)
    x, y = place[0] + speed[0] * t - corner[0], place[1] + speed[1] * t - gravity * t * t / 2 - corner[1]
    return bool(np.all(np.where(y > 0, np.hypot(x, y), x) > reach))


def act(t, q, v, level, memory, p):
    radius, gravity = level.body(GREEN).radius, -level.gravity[1]
    lift = max(f.acceleration for f in level.thrusters)
    corner = edge(level, q, FIRST, 0, 1), edge(level, q, FIRST, 1, 1)
    if q[GREEN, 0] - radius > edge(level, q, SECOND, 0, 1):
        height = q[GOAL, 1]
    elif falls_past(corner, q[GREEN, :2], v[GREEN, :2], gravity, radius + p.room):
        height = (edge(level, q, FLOOR, 1, 1) + edge(level, q, SECOND, 1, -1)) / 2
    else:
        height = (corner[1] + edge(level, q, CEILING, 1, -1)) / 2

    miss = height - q[GREEN, 1]
    brake = p.stop * (gravity if miss > 0 else lift - gravity)
    climb = math.copysign(min(p.near * abs(miss), math.sqrt(2 * brake * abs(miss))), miss)
    push = p.push * (np.array([p.speed, climb]) - v[GREEN, :2]) + [0, gravity]
    u = np.zeros(6)
    for f in level.thrusters:
        u[f.input] = push @ [math.cos(q[GREEN, 2] + f.angle), math.sin(q[GREEN, 2] + f.angle)] / f.acceleration
    return u
