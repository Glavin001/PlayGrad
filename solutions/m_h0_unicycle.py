"""The green bar sits on a pole on one driven wheel, over a deadly floor. Lean it toward the goal, and keep the wheel rolling under it until its end meets the goal."""
import numpy as np

PARAMS = dict(lean=5.,    # motor per radian of error in the lean of the bar from straight above the wheel
              rate=.3,    # motor per rad/s of leaning speed. From .5 up the motor chatters in our version
              speed=.8,   # wanted speed toward the goal
              push=.15)   # radians of lean wanted per unit/s of missing speed
WINS = .9
GREEN, WHEEL, GOAL = 4, 6, 7


def act(t, q, v, level, memory, p):
    arm, slide = q[GREEN, :2] - q[WHEEL, :2], v[GREEN, :2] - v[WHEEL, :2]
    lean, rate = np.arctan2(arm[0], arm[1]), (slide[0] * arm[1] - slide[1] * arm[0]) / (arm @ arm)
    toward = np.sign(q[GOAL, 0] - q[GREEN, 0])
    wanted = np.clip(p.push * (toward * p.speed - v[GREEN, 0]), -.15, .15)
    # Leaning right: roll right, so -1. The wheel then runs under the bar and its reaction turns the bar back.
    return [np.clip(-p.lean * (lean - wanted) - p.rate * rate, -1, 1), 0, 0, 0, 0, 0]
