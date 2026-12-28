"""Green is a ball without gravity. One thruster pushes it right and one pushes it up, both through its middle, so it can never slow down, only turn by adding speed on the
other axis. Every path that only leads right and up is open to it.

The straight line to the goal would scrape the lower right corner of the lowest red block. So green flies toward the goal, or, as long as a corner is in the way, along the
steepest line that passes below that corner with some room. It wants the lowest velocity in this direction that has no component below the one it already has. Beyond the
blocks nothing can go wrong: the ceiling and the right wall are plain and both lead to the goal in the corner."""
import math

import numpy as np

PARAMS = dict(room=.12,  # free space in units between green and a corner
              speed=1.,  # least speed in units/s, enough to arrive in half of the time
              top=8.,    # highest wanted speed in units/s. High, because an opening that pushed green up needs a fast escape to the right
              push=10.)  # acceleration per unit/s of missing speed
WINS = .9


def act(t, q, v, level, memory, p):
    green, ball = level.of("green")[0], level.of("goal")[0]
    x, y, angle = q[green.id]
    heading = math.atan2(q[ball.id, 1] - y, q[ball.id, 0] - x)
    for b in level.of("hazard"):
        dx = q[b.id, 0] + max(a for a, _ in b.corners) - x  # to the block's lower right corner
        dy = q[b.id, 1] + min(c for _, c in b.corners) - y
        if dy > 0:
            heading = min(heading, math.atan2(dy, dx) - math.asin(min(1, (green.radius + p.room) / math.hypot(dx, dy))))
    heading = max(heading, 0)

    way, speed = np.array([math.cos(heading), math.sin(heading)]), v[green.id, :2]
    wanted = max([p.speed] + [s / max(w, .01) for s, w in zip(speed, way)])
    push = p.push * (way * min(wanted, p.top) - speed)
    u = np.zeros(6)
    for f in level.thrusters:
        u[f.input] = push @ [math.cos(angle + f.angle), math.sin(angle + f.angle)] / f.acceleration
    return u
