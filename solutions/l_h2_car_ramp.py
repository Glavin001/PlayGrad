"""The goal block stands on the left, behind a hazard strip that kills the green front wheel. A steep ramp just before the strip is the only way over. The car starts
at the foot of the ramp, too slow to jump, so it first backs away to the right, then drives flat out and leaves the ramp fast enough to fly over the strip."""
import numpy as np

PARAMS = dict(start=3.8,   # the car backs up until its centre is this far right. 3 is too short for the jump, anything from 3.2 to 4.5 works
              lean=.75,    # largest nose-up angle at full drive, a little more than the ramp's slope of .62
              ease=4.)     # how fast the drive drops beyond that angle: the wheels' reaction lifts the nose, and a full wheelie throws the car on its back
WINS = .9
CAR = 5


def act(t, q, v, level, memory, p):
    if q[CAR, 0] > p.start:
        memory["run"] = True
    if not memory.get("run"):
        return [-1, 0, 0, 0, 0, 0]
    # one input drives both wheels: +1 spins them counter-clockwise, which rolls the car left, to the goal, and turns the body clockwise, nose up
    nose_up = -q[CAR, 2]
    return [np.clip(1 - p.ease * (nose_up - p.lean), -1, 1), 0, 0, 0, 0, 0]
