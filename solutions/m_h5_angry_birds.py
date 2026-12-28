"""The green ball sits on the long arm of a plank that a motor turns on top of a post. No throw is needed: raise the long arm to a gentle slope. The ball rolls
down the plank to the right, over the post, drops to the floor and rolls on into the big goal ball. The hazard stays behind the goal ball."""
import numpy as np

PARAMS = dict(slope=.4,   # wanted downhill angle of the plank to the right, in rad
              gain=8.)    # wanted turning speed per rad of wrong angle, in 1/s
WINS = .9
PLANK = 4


def act(t, q, v, level, memory, p):
    turn = p.gain * (-p.slope - q[PLANK, 2])  # wanted spin of the plank
    # the motor holds a speed by itself. +1 turns the plank clockwise at top speed, which raises the long arm on the left
    return [0, np.clip(-turn / level.motors[0].top_speed, -1, 1), 0, 0, 0, 0]
