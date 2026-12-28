"""Catch, pass, catch, shoot. A raised flipper and the slope behind it form a V in which any ball comes to rest, and from rest every shot is the same shot.
To shoot, the flipper drops a little, the ball rolls out along it, and at the right distance from the hinge the flipper swings up.
The big ball blocks the way from the left flipper to the goal, so a soft swing passes the ball over the gap, below the big ball, to the right flipper.
The goal is above the right flipper, and a swing at full power sends the ball up into it. A ball that comes down on a flipper again is caught and played again."""
import math
from types import SimpleNamespace

import numpy as np

# out: angle at which the ball rolls out (0 = level, + = tip up). hit: distance from the hinge at which it is hit.
# swing: motor power of the hit. stop: angle at which the hit ends.
PARAMS = dict(passing=dict(out=-.32, hit=.8, swing=.55, stop=.05),  # the left flipper stops about level, so that the ball leaves it forward and not backward
              shooting=dict(out=-.13, hit=.65, swing=1., stop=.8),
              wait=.35,          # angle of a flipper that waits for the ball: low enough to keep the gap narrow, high enough to hold the ball at the hinge
              rest=.1, near=.3,  # the ball lies in the V when it is slower than this and this near to the hinge; on the slope it also stops, but only to turn
              gain=8.)           # motor command per radian of angle error
WINS = .9
LEFT, RIGHT, GREEN = 4, 6, 15


def act(t, q, v, level, memory, p):
    u, ball = np.zeros(6), q[GREEN, :2]
    for flipper, side, shot in ((LEFT, 1, p.passing), (RIGHT, -1, p.shooting)):  # side: x direction from the hinge to the tip
        shot = SimpleNamespace(**shot)
        joint = next(j for j in level.joints if j.a == flipper)
        motor = next(m for m in level.motors if m.a == flipper)
        angle, axis = side * q[flipper, 2], side * np.array([math.cos(q[flipper, 2]), math.sin(q[flipper, 2])])
        along = (ball - q[flipper, :2]) @ axis - side * joint.at_a[0]  # distance of the ball from the hinge along the flipper
        reach = 2 * abs(level.body(flipper).corners[0][0])
        state = memory.get(flipper, "wait")
        if along > reach or ball[1] > level.body(flipper).start[1] + reach:
            state = "wait"
        elif state == "wait" and along < p.near and np.hypot(*v[GREEN, :2]) < p.rest:
            state = "roll"
        elif state == "roll" and along > shot.hit:
            state = "hit"
        memory[flipper] = state
        target = dict(wait=p.wait, roll=shot.out, hit=shot.stop)[state]
        power = shot.swing if state == "hit" else 1
        u[motor.input] = -side * np.clip(p.gain * (target - angle), -1, power)
    return u
