"""The goal falls from high above the green ball, which stands on one driven wheel. Keep the ball upright and under the goal until it lands."""
import numpy as np

PARAMS = dict(lean=8.,    # motor per radian that the ball leans from straight above the wheel
              rate=1.2,   # motor per rad/s of leaning speed
              place=.3)   # radians of lean wanted per metre to the goal
WINS = .9
GOAL, GREEN, WHEEL = 4, 5, 6


def act(t, q, v, level, memory, p):
    arm, slide = q[GREEN, :2] - q[WHEEL, :2], v[GREEN, :2] - v[WHEEL, :2]
    lean, rate = np.arctan2(arm[0], arm[1]), (slide[0] * arm[1] - slide[1] * arm[0]) / (arm @ arm)
    wanted = np.clip(p.place * (q[GOAL, 0] - q[GREEN, 0]), -.2, .2)
    # Leaning right: roll right, so -1. The wheel then runs under the ball and its reaction turns the ball back.
    return [0, np.clip(-p.lean * (lean - wanted) - p.rate * rate, -1, 1), 0, 0, 0, 0]
