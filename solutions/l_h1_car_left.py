"""A car on two driven wheels faces the tall goal block, with its green wheel in front. There is no hazard. Drive at the block until the green wheel meets it."""
import numpy as np

PARAMS = dict(speed=5.,  # wanted speed toward the goal, above the 4.0 (18 rad/s x 0.22) that the wheels can reach, so it drives flat out
              gain=2.)   # how strongly the wheels correct a wrong speed
WINS = .9


def act(t, q, v, level, memory, p):
    wheel, goal = level.of("green")[0].id, level.of("goal")[0].id
    toward = np.sign(q[goal, 0] - q[wheel, 0])
    # one input drives both wheels: +1 spins them counter-clockwise, which rolls the car left
    return [np.clip(p.gain * (v[wheel, 0] - toward * p.speed), -1, 1), 0, 0, 0, 0, 0]
