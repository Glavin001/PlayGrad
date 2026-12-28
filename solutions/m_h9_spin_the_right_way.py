"""A ball falls toward the tip of an upright bar that a motor turns about its lower end. The goal is far right on a hazard floor. While the ball is above the tip,
hold the bar to its left, so that it falls past the tip on the right side. Then swing right at full speed and bat it over. The right wall stops a long throw above the goal.
A ball that has already fallen on the left lands on the pivot. The same swing goes round, scoops it up from below and throws it over the top."""
import numpy as np

PARAMS = dict(gap=.34,  # wanted distance of the falling ball's centre to the right of the bar's centre line. They touch at .21, the rest is run-up
              gain=8.,  # motor command per unit of error in that distance
              damp=.1,  # motor command per rad/s of swing, against overshoot
              low=.1)   # swing once the ball's centre is less than this above the tip, along the bar. The ball's radius is .15, so its side is in reach
WINS = .9
BAR, PIVOT, GREEN = 4, 6, 7


def act(t, q, v, level, memory, p):
    c, s = np.cos(q[BAR, 2]), np.sin(q[BAR, 2])
    x, y = q[GREEN, :2] - q[PIVOT, :2]
    side, along = c * x + s * y, c * y - s * x  # the ball in the bar's frame, from the pivot
    tip = level.body(BAR).corners[0][1] - level.joints[0].at_a[1]
    # +1 swings the bar clockwise, so its upper end goes right
    u = p.gain * (side - p.gap) + p.damp * v[BAR, 2] if along > tip + p.low else 1.
    return [np.clip(u, -1, 1), 0, 0, 0, 0, 0]
