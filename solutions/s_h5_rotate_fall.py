"""Goal and hazard are two boxes hinged together, falling from the ceiling to the green floor. The goal must land first, so it must hang below the hazard.

In the air nothing twists the pair as a whole: when the motor turns one box, the other turns back so that the total angular momentum stays the same.
Each hinge angle therefore belongs to one orientation of the pair. Work out that curve from the present state, take the hinge angle that puts the goal
lowest under the hazard, turn the motor to it and hold it there until the landing."""
import math

import numpy as np

PARAMS = dict(turn_cost=.01,  # height of clearance, in units per radian, that a longer turn must earn
              gain=6.,        # wanted hinge speed per radian of hinge error, 1/s
              step=.05)       # step of the hinge angle along the curve, rad
WINS = .9
GOAL, HAZARD = 5, 6


def turned(angle, points):
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(points) @ np.array([[c, s], [-s, c]])


def shares(goal_angle, hazard_angle, level):
    """The pair's angular momentum is goal_share * goal spin + hazard_share * hazard spin. Also returns the vector from goal to hazard."""
    goal, hazard, hinge = level.body(GOAL), level.body(HAZARD), level.joints[0]
    a, b = turned(goal_angle, hinge.at_a), turned(hazard_angle, hinge.at_b)
    reduced = goal.mass * hazard.mass / (goal.mass + hazard.mass)
    return goal.inertia + reduced * (a - b) @ a, hazard.inertia - reduced * (a - b) @ b, a - b


def clearance(goal_angle, hazard_angle, level):
    """How far the hazard's lowest corner is above the goal's lowest corner."""
    between = shares(goal_angle, hazard_angle, level)[2]
    return between[1] + turned(hazard_angle, level.body(HAZARD).corners)[:, 1].min() - turned(goal_angle, level.body(GOAL).corners)[:, 1].min()


def best_turn(goal_angle, hazard_angle, level, p):
    """The change of hinge angle, up to a full turn either way, that leaves the goal lowest."""
    best = clearance(goal_angle, hazard_angle, level), 0.
    for way in (p.step, -p.step):
        a, b = goal_angle, hazard_angle
        for k in range(1, int(2 * math.pi / p.step)):
            g, h, _ = shares(a, b, level)
            back = -way * h / (g + h)  # what the goal turns while the hinge turns by `way`
            a, b = a + back, b + back + way
            best = max(best, (clearance(a, b, level) - p.turn_cost * k * p.step, k * way))
    return best[1]


def act(t, q, v, level, memory, p):
    hinge = q[HAZARD, 2] - q[GOAL, 2]
    if not memory:
        memory["hinge"] = hinge + best_turn(q[GOAL, 2], q[HAZARD, 2], level, p)
    wanted = p.gain * (memory["hinge"] - hinge)
    return [np.clip(wanted / level.motors[0].top_speed, -1, 1), 0, 0, 0, 0, 0]
