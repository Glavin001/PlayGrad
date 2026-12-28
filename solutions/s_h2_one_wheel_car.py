"""The goal is the driven wheel of a plate. Roll it left into the green ball. The motor's reaction presses the plate's right end onto the floor, so it cannot tip over."""
import numpy as np

PARAMS = dict(speed=1.5,  # wanted speed toward the green ball, above the 1.05 (6 rad/s x 0.175) that the motor can reach, so it drives flat out
              gain=2.)    # how strongly the wheel corrects a wrong speed
WINS = .9
WHEEL, GREEN = 5, 6


def act(t, q, v, level, memory, p):
    toward = np.sign(q[GREEN, 0] - q[WHEEL, 0])
    # +1 spins the wheel counter-clockwise, which rolls it left
    return [np.clip(p.gain * (v[WHEEL, 0] - toward * p.speed), -1, 1), 0, 0, 0, 0, 0]
