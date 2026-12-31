"""The plate is a car on two driven wheels, with the goal ball ahead on its right and a hazard block behind it. Drive right until the plate meets the ball."""
import numpy as np

PARAMS = dict(speed=2.,  # wanted speed toward the goal, above the 1.2 (6 rad/s x 0.2) that the wheels can reach, so it drives flat out
              gain=2.)   # how strongly the wheels correct a wrong speed
WINS = .9
CAR, GOAL = 4, 8


def act(t, q, v, level, memory, p):
    toward = np.sign(q[GOAL, 0] - q[CAR, 0])
    # one input drives both wheels: +1 spins them counter-clockwise, which rolls the car left
    return [np.clip(p.gain * (v[CAR, 0] - toward * p.speed), -1, 1), 0, 0, 0, 0, 0]
