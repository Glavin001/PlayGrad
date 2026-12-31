"""The rod passes through the rail and only the wheels touch it, so the robot can hang from the rail with the grey wheel on top and the green wheel below. The goal is where
the green wheel then hangs. The green wheel can only get below the rail around one of its ends. So let the robot tip over, drive it with the green wheel in front until that
wheel drops over the end, then drive back along the rail on the grey wheel until the green wheel meets the goal. This first leads 1.4 units away from the goal.

The hard part is to keep the grey wheel on the rail while the green wheel swings down and under, because the swing pulls it toward the end. Only its friction pulls the robot
back. So the robot reaches the end slowly. While the rod is still level the grey wheel brakes gently: full power would lift it, as the motor turns the rod the other way.
Once the rod is steep the swing presses the grey wheel onto the rail, and it drives back at full power."""
import math

import numpy as np

PARAMS = dict(tilt=.05,  # a green wheel this far to the right of the grey one goes to the right end. Otherwise left, where the authored start tips by itself
              slow=.3,   # units/s, speed at which the green wheel reaches the end
              brake=1.,  # 1/s, extra speed per distance to the end
              gain=2.,   # power per error of that speed
              drop=.7,   # radii, the green wheel has left the rail once its centre is lower than this above it. Turning back sooner pulls it back onto the rail
              hold=.5,   # power per speed of the grey wheel while the rod is level
              steep=.5)  # the rod is steep once the green wheel hangs this share of the rod's length below the grey one
WINS = .9  # the original keeps .05 to .1 of the rail in reserve during the swing, our game only 0 to .05, so there an unlucky case can still lose
GREY, GREEN, GOAL, RAIL = 12, 13, 14, (4, 6)


def act(t, q, v, level, memory, p):
    parts = [level.body(i) for i in RAIL]
    left = min(b.start[0] + x for b in parts for x, _ in b.corners)
    right = max(b.start[0] + x for b in parts for x, _ in b.corners)
    top = max(b.start[1] + y for b in parts for _, y in b.corners)
    length = math.dist(level.body(GREY).start[:2], level.body(GREEN).start[:2])
    if q[GREEN, 1] > top + p.drop * level.body(GREEN).radius:  # the green wheel is on or above the rail
        way = 1 if q[GREEN, 0] - q[GREY, 0] > p.tilt else -1
        distance = right - q[GREEN, 0] if way > 0 else q[GREEN, 0] - left  # negative past the end, so it rounds the end even more slowly
        push = p.gain * (way * (p.slow + p.brake * distance) - v[GREEN, 0])
    elif q[GREY, 1] - q[GREEN, 1] < p.steep * length:  # it drops, the rod is still level
        push = -p.hold * v[GREY, 0]
    else:  # it swings under the rail or hangs there
        push = np.sign(level.body(GOAL).start[0] - q[GREY, 0])
    return [np.clip(-push, -1, 1), 0, 0, 0, 0, 0]  # +1 turns the wheels counter-clockwise, which rolls them left
