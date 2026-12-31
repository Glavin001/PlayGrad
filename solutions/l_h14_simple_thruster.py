"""Green is a rocket without gravity, with one thruster that pushes it ahead and one that pushes it up. Both push through its middle, so neither can turn it. From the
authored start it only has to fly straight ahead: it passes just above the floating hazard and hits the goal. But after a random opening it also drifts up, nothing on
board can push it down again, and it reaches the right wall somewhere above the goal.

There the wall turns it. Pressed against the wall its nose sticks by friction, so a gentle push up swings the tail up around the nose. Once the nose points down far
enough, the forward thruster pushes past the nose on the other side and swings or slides green down again. The goal is right below, so from then on it only has to drift.
If green came high, its tail meets the ceiling before the tilt is complete. Then it swings down from there and drifts more slowly. Only an opening that pushes up nearly
all the time brings green so close to the ceiling that there is no room left to point the nose down. Then it is lost: 2 of 480 random openings."""
import math

import numpy as np

PARAMS = dict(climb=.5,  # upward thrust while the tail swings up. The friction of the wall holds up to .4 of the forward thrust, a little more keeps green moving
              rise=.4,   # no more upward thrust above this speed in units/s, so that the tail does not hit the ceiling hard
              tilt=.6,   # nose-down angle in rad that is enough for the way down
              sink=1.2,  # wanted descent in units/s
              near=4.,   # wanted speed sideways per unit of distance to the goal, in 1/s
              push=5.)   # acceleration per unit/s of wrong speed
WINS = .9
WALL, CEILING, GREEN, GOAL = 2, 3, 4, 5


def act(t, q, v, level, memory, p):
    ahead, up = [next(f for f in level.thrusters if abs(f.angle - a) < .1) for a in (0, math.pi / 2)]
    corners = level.body(GREEN).corners
    long, high = max(a for a, b in corners), max(b for a, b in corners)
    wall = min(a for a, b in level.body(WALL).corners)
    ceiling = level.body(CEILING).start[1] + min(b for a, b in level.body(CEILING).corners)
    x, y, angle = q[GREEN]
    vx, vy, spin = v[GREEN]
    u = np.zeros(6)

    nose = x + long * abs(math.cos(angle)) + high * abs(math.sin(angle))
    tail = y + long * abs(math.sin(angle)) + high * abs(math.cos(angle))
    lever = math.atan2(high, long)  # the forward thruster swings green down around its nose when the nose points down more than this, and up otherwise

    if angle < -p.tilt or tail > ceiling - .01 and angle < -lever:
        memory["down"] = True
    elif angle > -lever and vy > -.05:  # no way down yet, swing again
        memory["down"] = False
    if not memory.setdefault("down", False):
        u[ahead.input] = 1
        if nose > wall - .01 and abs(vx) < .5 and vy < p.rise:
            u[up.input] = p.climb
    elif angle < -lever:
        ax, ay = p.push * (p.near * (q[GOAL, 0] - x) - vx), p.push * (-p.sink - vy)
        for f in (ahead, up):
            u[f.input] = (ax * math.cos(angle + f.angle) + ay * math.sin(angle + f.angle)) / f.acceleration
    return u
