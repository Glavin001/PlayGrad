"""The goal is a plate hinged on one driven round wheel. Roll it right until the plate meets the green ball. Balancing is not needed: the motor's
reaction tips the plate back until its tail rests on the floor, and if it tips forward instead, the plate's front edge still reaches the ball."""
import numpy as np

PARAMS = dict(speed=1.5,  # wanted speed toward the green ball, above the 0.94 (6 rad/s x 0.157) that the motor sustains, so it drives nearly flat out
              gain=2.)    # how strongly the wheel corrects a wrong speed
WINS = .9
WHEEL, GREEN = 5, 6


def act(t, q, v, level, memory, p):
    toward = np.sign(q[GREEN, 0] - q[WHEEL, 0])
    # +1 spins the wheel counter-clockwise, which rolls it left
    return [np.clip(p.gain * (v[WHEEL, 0] - toward * p.speed), -1, 1), 0, 0, 0, 0, 0]
