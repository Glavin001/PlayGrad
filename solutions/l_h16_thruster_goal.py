"""Green is a ball with one thruster that pushes it up and one that pushes it right. Both push through its middle, so in flight it does not turn. Nothing can push it left
and only gravity pulls it down, so speed to the right cannot be taken back. The floor is deadly, and full upward thrust beats gravity by only a fifth.

So climb first of all, with full thrust until near the height of the goal, then hold that height. The climb takes a time that follows from height, speed and spare thrust.
Go right just fast enough to need longer than that for the way across, and speed up as the climb gets done. Green then meets the goal from the left or from below. If it
still comes too fast, it stops at the right wall, straight below the goal, and climbs into it from there."""
import math

import numpy as np

PARAMS = dict(late=.6,    # share of the speed that would bring green below the goal just when the climb ends. Below 1, because weak thrusters climb more slowly
              hurry=.8,   # s, never plan the way across in less time than this
              near=2.,    # wanted climb per unit of height that is missing, in 1/s
              push=5.)    # acceleration per unit/s of wrong speed
WINS = .9
GOAL, GREEN = 4, 12


def act(t, q, v, level, memory, p):
    g = -level.gravity[1]
    dx, dy = q[GOAL, :2] - q[GREEN, :2]
    vx, vy = v[GREEN, :2]
    spare = max(f.acceleration for f in level.thrusters) - g
    # time until the climb of dy is done: dy = vy * time + spare * time^2 / 2
    climb = (math.sqrt(vy * vy + 2 * spare * dy) - vy) / spare if dy > 0 else 0.
    ax = p.push * (p.late * dx / max(climb, p.hurry) - vx)
    ay = p.push * (p.near * dy - vy) + g
    u = np.zeros(6)
    for f in level.thrusters:  # a touch of the wall can turn green, so use the direction in which each thruster points now
        a = q[GREEN, 2] + f.angle
        u[f.input] = (ax * math.cos(a) + ay * math.sin(a)) / f.acceleration
    return u
