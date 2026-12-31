"""A two-link arm hangs from a post and its green forearm must touch the goal ball, which floats up on the left, just within reach. Inverse kinematics gives the
shoulder and elbow angles that put the fingertip on the ball. The arm swings there on the ball's side, away from the hazard ball on the other side."""
import math

import numpy as np

PARAMS = dict(gain=8.)  # wanted turning speed of a joint per rad of wrong angle, in 1/s
WINS = .9
UPPER, FOREARM = 4, 5


def act(t, q, v, level, memory, p):
    shoulder, elbow = level.joints
    x, y = q[shoulder.b, :2]  # the shoulder sits at the center of the post
    goal = level.of("goal")[0].start
    dx, dy = goal[0] - x, goal[1] - y
    # lengths from shoulder to elbow and from elbow to fingertip. Both links point along their own -y
    a = shoulder.at_a[1] - elbow.at_a[1]
    b = elbow.at_b[1] - level.body(FOREARM).corners[1][1]
    # law of cosines: the bend that makes the arm as long as the distance to the ball. A ball further away than that asks for a straight arm
    bend = math.acos(np.clip((dx * dx + dy * dy - a * a - b * b) / (2 * a * b), -1, 1))
    # angle of the arm from hanging down, on the ball's side: positive to the right, negative to the left, so the way up never crosses the other side
    aim = math.atan2(dx, -dy) - math.atan2(b * math.sin(bend), a + b * math.cos(bend))
    turn_upper = p.gain * (aim - q[UPPER, 2])
    turn_elbow = p.gain * (bend - (q[FOREARM, 2] - q[UPPER, 2]))
    # the motors hold a speed by themselves. Input 0 is counted from the post, so +1 turns the upper arm clockwise. +1 of input 1 opens the elbow counter-clockwise
    return [np.clip(-turn_upper / level.motors[0].top_speed, -1, 1), np.clip(turn_elbow / level.motors[1].top_speed, -1, 1), 0, 0, 0, 0]
