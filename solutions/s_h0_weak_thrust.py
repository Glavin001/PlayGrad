"""The green ball falls toward the hazard floor and the goal ball falls 2.3 above it. The thruster is too weak to hover but points almost straight up,
so it brakes the fall and lets the goal catch up in the air. It also pushes slightly sideways and cannot turn. Before every decision, follow both
balls ahead for each throttle, and take the one that touches the goal highest above the floor."""
import math

import numpy as np

PARAMS = dict(throttles=11,  # how many throttle settings to compare, from 0 to 1
              step=1 / 60)   # time step of the prediction, s
# Openings 6, 7 and 8 cannot be won: they waste 0.2 s or more at about half thrust. Even at full thrust from then on, green lands on the hazard before
# the goal reaches it (opening 7 in PlayGrad: in the same step), and weaker thrust both lands earlier and closes the gap later. The other 13 of 16 are won.
WINS = .8
FLOOR, GREEN, GOAL = 0, 5, 6


def height_at_touch(throttle, q, v, level, step):
    """Green's height above the hazard when the goal reaches it at this steady throttle. If they do not meet in the air: minus the closest gap."""
    thruster, reach = level.thrusters[0], level.body(GREEN).radius + level.body(GOAL).radius
    angle, floor = q[GREEN, 2] + thruster.angle, q[FLOOR, 1] + max(y for _, y in level.body(FLOOR).corners) + level.body(GREEN).radius
    push = throttle * thruster.acceleration * np.array([math.cos(angle), math.sin(angle)])
    time = np.arange(0, 2, step)[:, None]
    green = q[GREEN, :2] + v[GREEN, :2] * time + (push + level.gravity) * time ** 2 / 2
    goal = q[GOAL, :2] + v[GOAL, :2] * time + np.array(level.gravity) * time ** 2 / 2
    height, gap = green[:, 1] - floor, np.hypot(*(goal - green).T) - reach
    air = (height > 0) | (time[:, 0] == 0)
    touch = np.flatnonzero(air & (gap <= 0))
    return height[touch[0]] if len(touch) else -gap[air].min()


def act(t, q, v, level, memory, p):
    best = max(np.linspace(1, 0, p.throttles), key=lambda throttle: height_at_touch(throttle, q, v, level, p.step))
    return [0, 0, 0, 0, best, 0]
