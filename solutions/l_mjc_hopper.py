"""Hop upright all the way. The robot is a foot, a shin, a thigh and a green trunk, the goal is a wall 4.4 units to the right, and green must not touch the floor.
Lean:  the foot is flat, the knee is bent and the ankle tips the body forward, no faster than it can be caught.
Push:  point the toe while the trunk swings back. The floor then pushes in front of the mass, which turns the forward spin of the lean into a backward spin.
Fly:   the legs swing forward under the body and the foot stays level. This turns the body forward, and the backward spin of the push makes up for it.
So the pitch is set at take-off: the toe leaves the floor as soon as the spin is enough to land upright. Contact and state give the phase, not the clock."""
import math

import numpy as np

# Joint targets are foot - shin, shin - thigh, thigh - trunk. Positive lifts the toe and curls the body forward. The joints stop at .79.
PARAMS = dict(ankle=.65, knee=-.55,   # leaning: ankle and knee
              speed=.7, brake=.5,     # wanted speed while leaning, and how much the ankle changes per unit of speed error
              spin=1., catch=.2,      # a forward spin above this, in rad/s, is held back by the ankle, by this much per rad/s
              flat=3.,                # with the toe up, the ankle points it down by this much per radian, so that it never rests on its heel
              trunk=-.5, back=4.,     # trunk angle while leaning, further forward by this much per unit that the mass is behind the foot
              ahead=.14, lead=.1,     # push once the mass, plus this many seconds of travel, is this far in front of the middle of the foot,
              early=.01,              # earlier by this much per rad/s of forward spin,
              tip=.07,                # or once the heel lifts by this angle, because the body then falls over the toe
              settle=-1., reach=.04,  # but not while it still drops faster than this after landing, or with the foot higher than this
              push=(-.78, -.78), swing=.3,  # pushing: ankle and knee, and the trunk angle. The knee stays bent, the ankle does the work
              land=-.2, air=.28,      # let go when the mean angle of trunk, thigh and shin will be this after this many seconds in the air
              tuck=(-.7, .7),         # flying: knee and hip
              gain=25., touch=.01)    # joint speed per radian of error, and the height at which the toe has left the floor or lands on it
WINS = .85  # both games win all 17 cases. On 96 other random openings PlayGrad's version won 89 %: the rest fell or ran out of time
TRUNK, THIGH, SHIN, FOOT = 4, 5, 6, 7
BODY = [TRUNK, THIGH, SHIN, FOOT]
FLOOR = .4


def act(t, q, v, level, memory, p):
    mass, inertia = np.array([[level.body(b).mass, level.body(b).inertia] for b in BODY]).T
    centre, (speed, rise) = mass @ q[BODY, :2] / mass.sum(), mass @ v[BODY, :2] / mass.sum()
    r, w = q[BODY, :2] - centre, v[BODY, :2] - [speed, rise]
    spin = (mass @ (r[:, 0] * w[:, 1] - r[:, 1] * w[:, 0]) + inertia @ v[BODY, 2]) / (mass @ (r ** 2).sum(1) + inertia.sum())  # of the whole body
    pitch = q[[TRUNK, THIGH, SHIN], 2].mean()
    x, (_, y, a) = centre[0] - q[FOOT, 0], q[FOOT]
    height = min(y + cx * math.sin(a) + cy * math.cos(a) for cx, cy in level.body(FOOT).corners) - FLOOR

    mode = memory.get("mode", "fly")
    if mode == "push" and (height > p.touch or pitch + p.air * spin > p.land):
        mode = "fly"
    if mode == "fly" and height < p.touch and rise < 0:
        mode = "lean"
    if mode == "lean" and height < p.reach and rise > p.settle and (x + p.lead * speed - p.early * spin > p.ahead or x > 0 and a < -p.tip):
        mode = "push"
    memory["mode"] = mode

    if mode == "lean":
        ankle = p.ankle + p.brake * (p.speed - speed) - p.catch * max(0, -spin - p.spin) - p.flat * max(0, a - .1)
        wanted = ankle, p.knee, q[THIGH, 2] - p.trunk - p.back * min(x, 0)
    elif mode == "push":
        wanted = *p.push, q[THIGH, 2] - p.swing
    else:
        wanted = -q[SHIN, 2], *p.tuck
    bend = np.array([q[FOOT, 2] - q[SHIN, 2], q[SHIN, 2] - q[THIGH, 2], q[THIGH, 2] - q[TRUNK, 2]])
    return [*np.clip(p.gain * (np.clip(wanted, -.78, .78) - bend) / 18, -1, 1), 0, 0, 0]
