"""A plate carries an arm with a green wheel on top, and one input turns both joints the same way. The goal ball lies on the floor to the right. Swing the arm over
toward the ball until the wheel stands on the floor in front of the plate. The same turn then rolls the wheel to the ball and drags the plate along.
The arm's reaction lifts the plate and may tip it over the arm. That does no harm: the plate only trails, and easing off to prevent it stalls the vehicle."""
import numpy as np

PARAMS = dict(speed=2.,  # wanted speed of the wheel toward the ball
              gain=2.)   # how strongly the motors correct a wrong speed
WINS = .9
WHEEL, BALL = 6, 7


def act(t, q, v, level, memory, p):
    toward = np.sign(q[BALL, 0] - q[WHEEL, 0])
    # +1 turns the arm and the wheel counter-clockwise, which is to the left
    return [np.clip(p.gain * (v[WHEEL, 0] - toward * p.speed), -1, 1), 0, 0, 0, 0, 0]
