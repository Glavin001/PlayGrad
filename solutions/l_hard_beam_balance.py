"""A green ball lies on a motor-driven seesaw above a deadly floor. Keep it on the beam to the last decision.

The goal hangs 1.4 units above the ball. The beam turns at up to 2.4 rad/s, so its end moves at 1.7 units/s and throws the ball 0.15 units up at most."""
import numpy as np

PARAMS = dict(place=.5,   # slope of the beam per unit that the ball is off the middle, in rad
              speed=.5,   # slope per unit/s of the ball's speed
              gain=8.)    # wanted turning speed per radian of wrong slope, 1/s
WINS = .9
BALANCE = True
BEAM, GREEN = 4, 12


def act(t, q, v, level, memory, p):
    off, moving = q[GREEN, 0] - q[BEAM, 0], v[GREEN, 0] - v[BEAM, 0]
    slope = np.clip(p.place * off + p.speed * moving, -.4, .4)  # the side with the ball goes up
    turn = p.gain * (slope - q[BEAM, 2])
    return [np.clip(-turn / level.motors[0].top_speed, -1, 1), 0, 0, 0, 0, 0]  # +1 turns the beam clockwise
