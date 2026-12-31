"""Green is a ball on a ramp with a thruster box behind it, and the goal is a ball on the floor beyond the upper end of the ramp. The box shoots the ball up the
ramp and over the end. The ball lands short of the goal and rolls on into it, since nothing slows it on the flat floor.

A steady push fails: the ball turns against the box, and that friction lifts the light box until it climbs over the ball. So the box gives short kicks. It
thrusts only while it sits flat on the ramp. A kick lifts it, the thrust ends, the box drops back while the ball rolls ahead, and the gap is the run-up for the
next kick. The kicks end when the ball is fast enough to roll over the end by itself, so the box stays behind and does not land in the ball's way."""
import math

import numpy as np

PARAMS = dict(over=.8,   # speed that the ball should still have at the end of the ramp, enough to cross the floor in time
              push=.7,   # thrust of a kick. .6 to .8 win the same cases
              lift=.02,  # the box sits flat when it is less than this above the ramp,
              rise=.2,   # moves less than this toward or away from it
              tilt=.1)   # and is turned less than this against it, in rad
# 15 of 16. Seven random decisions leave the box tipping onto its side. Then its thruster points away from the ramp, and nothing can turn the box back.
WINS = .9
RAMP, BOX, GREEN = 4, 5, 6


def act(t, q, v, level, memory, p):
    angle = q[RAMP, 2]
    along, normal = np.array([math.cos(angle), math.sin(angle)]), np.array([-math.sin(angle), math.cos(angle)])
    length, thick = np.max(level.body(RAMP).corners, axis=0)  # half of each
    left = length - (q[GREEN, 0] - q[RAMP, 0]) / math.cos(angle)  # way of the ball to the end of the ramp, negative once it is over
    slowing = -level.gravity[1] * math.sin(angle) * 2 / 3  # of a disc that rolls uphill
    wanted = math.sqrt(p.over ** 2 + 2 * slowing * max(left, 0))
    height = (q[BOX, :2] - q[RAMP, :2]) @ normal - thick - np.max(level.body(BOX).corners, axis=0)[1]
    sits = height < p.lift and abs(v[BOX, :2] @ normal) < p.rise and abs(math.remainder(q[BOX, 2] - angle, math.tau)) < p.tilt
    u = np.zeros(6)
    if left > 0 and sits and v[GREEN, :2] @ along < wanted:
        u[level.thrusters[0].input] = p.push
    return u
