"""Green is a ball that would fall into the floor. One thruster lifts it and one pushes it left, both through its middle, so it keeps its angle in free flight.
Gravity can stop a climb, but nothing on board can take speed to the left away again.

The straight line to the goal passes between the two hazard blocks with room on both sides. So green flies toward the goal, and the direction is what counts, not the speed:
when it already drifts left faster than planned, it climbs faster by the same factor and still arrives at the goal, not at the wall beside it."""
import math

import numpy as np

PARAMS = dict(speed=.9,  # least speed in units/s. Slow leaves time to correct the course, and .9 arrives in about half of the 256 decisions
              top=8.,    # highest wanted speed in units/s. High, because an opening that pushed green left needs a fast climb
              push=10.)  # acceleration per unit/s of missing speed
WINS = .9


def act(t, q, v, level, memory, p):
    green, goal = level.of("green")[0].id, level.of("goal")[0].id
    dx, dy = q[goal, :2] - q[green, :2]
    way = np.array([min(dx, 0.), max(dy, .01)])  # only left and up, green cannot turn back
    way /= math.hypot(*way)
    wanted = max(p.speed, v[green, 0] / min(way[0], -.01), v[green, 1] / max(way[1], .01))
    push = p.push * (way * min(wanted, p.top) - v[green, :2]) - level.gravity
    u = np.zeros(6)
    for f in level.thrusters:
        angle = q[green, 2] + f.angle
        u[f.input] = push @ [math.cos(angle), math.sin(angle)] / f.acceleration
    return u
