"""A two-link arm hangs from a post. Its forearm is the goal and must touch the green ball, which is fixed just above the post. The upper arm is the hazard.
So the upper arm rises on the right only until the ball is within the forearm's reach, and the forearm folds back over the post and points at the ball."""
import math

import numpy as np

PARAMS = dict(gain=8.)  # wanted turning speed of a joint per rad of wrong angle, in 1/s
WINS = .9
UPPER, FOREARM = 4, 5


def act(t, q, v, level, memory, p):
    shoulder, elbow = level.joints
    ball, upper = level.of("green")[0], level.body(UPPER)
    x, y = q[shoulder.b, :2]  # the shoulder sits at the center of the post
    dx, dy = q[ball.id, 0] - x, q[ball.id, 1] - y
    far = math.hypot(dx, dy)
    # lengths from shoulder to elbow and from elbow to fingertip. Both links point along their own -y
    a = shoulder.at_a[1] - elbow.at_a[1]
    b = elbow.at_b[1] - level.body(FOREARM).corners[1][1]
    # angle between the upper arm and the direction of the ball: below `near` the hazard touches the ball, above `wide` the fingertip no longer reaches it.
    # The middle leaves the most room for error on both sides
    near = math.asin((ball.radius + upper.corners[0][0]) / far)
    wide = math.acos(np.clip((a * a + far * far - (b + ball.radius) ** 2) / (2 * a * far), -1, 1))
    # angles from hanging down, positive to the right. The ball is at about pi, and the upper arm stops short of it on the right
    aim = math.atan2(dx, -dy) % (2 * math.pi) - (near + wide) / 2
    # the forearm points from where the elbow is now to the ball. The bend stays in 0..2 pi, so it folds counter-clockwise, over the post
    angle = q[UPPER, 2]
    ex, ey = x + a * math.sin(angle), y - a * math.cos(angle)
    bend = (math.atan2(q[ball.id, 0] - ex, ey - q[ball.id, 1]) - angle) % (2 * math.pi)
    turn_upper = p.gain * (aim - angle)
    turn_elbow = p.gain * (bend - (q[FOREARM, 2] - angle))
    # the motors hold a speed by themselves. Input 0 is counted from the post, so +1 turns the upper arm clockwise. +1 of input 1 bends the elbow counter-clockwise
    return [np.clip(-turn_upper / level.motors[0].top_speed, -1, 1), np.clip(turn_elbow / level.motors[1].top_speed, -1, 1), 0, 0, 0, 0]
