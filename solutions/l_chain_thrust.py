"""A chain lies over the green ball: the goal is its left link, the hazard its right link, and each end has a thruster that pulls outward. Let the chain slide over
the ball to the right. The thruster on the goal brakes it, because without that tension the goal's end whips over the ball without touching it."""
import numpy as np

PARAMS = dict(speed=.5,  # wanted sliding speed along the chain, to the right
              hold=.6,   # brake at the wanted speed. The hazard's end pulls with 1, so the chain stays taut between them
              gain=1.)   # how strongly both thrusters correct a wrong speed
WINS = .9


def act(t, q, v, level, memory, p):
    chain = [b.id for b in level.bodies if b.moves]
    angle = q[chain, 2]
    # each link's angle points along the chain toward the hazard's end, so this is the speed along the chain, whatever its shape
    slide = np.mean(v[chain, 0] * np.cos(angle) + v[chain, 1] * np.sin(angle))
    correct = p.gain * (slide - p.speed)
    return [0, 0, 0, 0, np.clip(p.hold + correct, 0, 1), np.clip(1 - correct, 0, 1)]
