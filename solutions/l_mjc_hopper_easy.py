"""Hop, and crawl after a fall. The robot is a foot, a shin, a thigh and a green trunk, and the goal is a wall 4.4 units to the right.
Hop: lean until the mass is ahead of the foot, straighten the leg and point the toe, then swing the foot back under the mass before it lands.
Crawl: lying on its front, the foot reaches forward, goes down, rakes back and lifts, while the trunk swings against it. The two leg angles give the phase.
The clock is never used. Most games end in a crawl, so this does not carry over to l/mjc_hopper, whose floor is a hazard."""
import math

import numpy as np

# Joint targets are foot - shin, shin - thigh, thigh - trunk. Positive lifts the toe and curls the body forward. The joints stop at .79.
PARAMS = dict(load=(.5, 0., .5),      # standing: the ankle pulls the body over the foot, the trunk bows
              ahead=.11,              # push once the mass is this far in front of the middle of the foot. Less, and it falls on its back
              push=(-.75, -.2, -.4),  # pushing: point the toe, open knee and hip
              fast=.6, ease=.5,       # above this speed the toe pushes less, by this share per unit of speed
              curl=.2, place=3.,      # flying: curl of knee and hip, and how strongly a misplaced foot changes it
              land=.08, lead=.1,      # land the foot this far ahead of the mass, plus this many seconds of travel
              damp=.06,               # seconds by which the foot's own motion is looked ahead
              flat=1.3,               # leaning forward more than this on average means it lies down
              reach=.75, lift=.5, fold=-.4,  # crawling: swing of the ankle, swing of the knee and its middle
              step=1.6,               # how far the wanted phase runs ahead of the real one, in radians
              rear=1., bow=-.3, late=.36,    # swing of the trunk against the foot, its middle, and its phase shift
              gain=60., touch=.03)    # joint speed per radian of error, and the height that counts as touching the floor
WINS = .9
TRUNK, THIGH, SHIN, FOOT = 4, 5, 6, 7
BODY = [TRUNK, THIGH, SHIN, FOOT]
FLOOR = .4


def act(t, q, v, level, memory, p):
    bend = np.array([q[FOOT, 2] - q[SHIN, 2], q[SHIN, 2] - q[THIGH, 2], q[THIGH, 2] - q[TRUNK, 2]])
    if q[[SHIN, THIGH, TRUNK], 2].mean() < -p.flat:
        memory["mode"] = "load"
        phase = math.atan2((bend[1] - p.fold) / p.lift, bend[0] / p.reach) + p.step
        wanted = [p.reach * math.cos(phase), p.fold + p.lift * math.sin(phase), p.bow - p.rear * math.cos(phase + p.late)]
    else:
        wanted = hop(q, v, level, memory, p)
    return [*np.clip(p.gain * (np.clip(wanted, -.78, .78) - bend) / 18, -1, 1), 0, 0, 0]


def hop(q, v, level, memory, p):
    mass = np.array([level.body(b).mass for b in BODY])
    x, speed, rise = mass @ np.column_stack([q[BODY, 0], v[BODY, :2]]) / mass.sum()
    _, y, a = q[FOOT]
    down = min(y + cx * math.sin(a) + cy * math.cos(a) for cx, cy in level.body(FOOT).corners) < FLOOR + p.touch
    mode = memory.get("mode", "load")
    if mode == "push" and not down:
        mode = "fly"
    elif mode == "fly" and down and rise < 0:
        mode = "load"
    if mode == "load" and down and x - q[FOOT, 0] > p.ahead:
        mode = "push"
    memory["mode"] = mode
    if mode == "load":
        return p.load
    if mode == "push":
        return p.push[0] * np.clip(1 - p.ease * (speed - p.fast), 0, 1), p.push[1], p.push[2]
    # flying: the foot stays level, and curling the body brings it forward
    behind = x + p.land + p.lead * speed - q[FOOT, 0] - p.damp * (v[FOOT, 0] - speed)
    return -q[SHIN, 2], p.curl + p.place * behind, p.curl + p.place * behind
