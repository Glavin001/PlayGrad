"""The goal is a plate on one driven wheel. Roll it left until it meets the green ball. Its right end drags on the floor and keeps it from tipping over."""
import numpy as np

PARAMS = dict(speed=1.5,  # wanted speed to the left
              gain=2.)    # how strongly the wheel corrects a wrong speed
WINS = .9
PLATE, WHEEL, GREEN = 4, 5, 6


def act(t, q, v, level, memory, p):
    toward = np.sign(q[GREEN, 0] - q[WHEEL, 0])
    # +1 spins the wheel counter-clockwise, which rolls it left
    return [np.clip(p.gain * (v[WHEEL, 0] - toward * p.speed), -1, 1), 0, 0, 0, 0, 0]
