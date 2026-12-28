"""The motor turns the lower gear, whose teeth turn the upper gear the other way. Turn the upper gear so that the ball lands in the gap between two of its teeth, let
the ball come to rest against the left tooth, then lower that tooth slowly until the ball rolls over its end and falls onto the goal at the lower left.

The last part needs care. The ball arrives at 7 units/s, .12 per physics step, and the goal's top is only .084 above the hazard floor. So in about three of ten falls
the ball first touches both in the same step, which counts as lost. While the ball rolls over the end of the tooth, a small model of the roll and the fall says how high
the ball will be in the step in which it reaches the goal, and small corrections of the tooth's speed keep that height between the goal's top and the floor."""
import math

import numpy as np

PARAMS = dict(push=1.,    # before the landing: how strongly the lower gear hurries when the upper gear turns too slowly
              free=.6,    # rad, from here to 1.2 no lower tooth touches the upper gear, so it coasts and pushing it is over
              stop=.75,   # rad, the lower gear waits here. Its tooth then holds the upper gear so that the ball can rest against the left tooth
              hold=6.,    # 1/s, how fast the lower gear closes an angle error
              rest=.05,   # units/s, slower than this the ball has come to rest
              slow=.5,    # rad/s, how fast the upper gear then carries the ball to the left
              edge=.01,   # the ball rolls over the end of the tooth once it is this far to the left of the tooth's corner
              roll=-.1,   # rad/s, the speed of the upper gear during that roll. It must nearly stand: past 1.77 rad the lower tooth lets go of it
              reach=.5,   # rad/s, the largest correction of that speed
              aim=.6,     # wanted height at the goal, 0 = floor, 1 = top of the goal. A little high, as real contacts carry the ball less than the model's
              dead=.15,   # an error of that height that needs no correction
              cost=.1,    # height error that is worth a correction of 1 rad/s
              turn=1.2,   # speed of the lower gear per speed of the upper gear
              gain=2.)    # correction of the lower gear per error in the speed of the upper gear
WINS = .7  # both games win all 16, but some of that is luck: slightly different settings won 13 to 16 in the original, where the ball can touch goal and hazard in one step
FLOOR, GOAL, UPPER, LOWER, GREEN, TEETH = 0, 10, 12, 13, 14, (4, 5)
STEP, EIGHTH = 1 / 60, math.pi / 4


def top(body):
    return body.start[1] + max(y for _, y in body.corners)


def landing(ball, speed, gear, corner, spin, g, level):
    """Roll over a tooth's corner that turns with this spin about the gear's centre, then fall. Height in the first step that reaches the goal: 0 = floor, 1 = its top"""
    r, goal, floor = level.body(GREEN).radius, top(level.body(GOAL)), top(level.body(FLOOR))
    (x, y), (vx, vy), (cx, cy) = ball - gear, speed, corner - gear
    rolls = True
    for _ in range(400):
        vy -= g * STEP
        if rolls:
            cx, cy = cx - spin * STEP * cy, cy + spin * STEP * cx
            far = math.hypot(x - cx, y - cy)
            nx, ny = (x - cx) / far, (y - cy) / far
            # the corner stops the ball's motion into it, and takes back a fifth of the overlap per step
            press = -((vx + spin * cy) * nx + (vy - spin * cx) * ny) + .2 * (r - far) / STEP
            rolls = press > 0 or far < r
            if press > 0:
                along = g * STEP * nx / 3  # a disc that rolls without slipping keeps a third of the pull along the surface as spin
                vx, vy = vx + press * nx - along * ny, vy + press * ny + along * nx
        x, y = x + vx * STEP, y + vy * STEP
        if gear[1] + y - r < goal:
            return (gear[1] + y - r - floor) / (goal - floor)
    return math.inf


def act(t, q, v, level, memory, p):
    ball, speed, gear, angle, spin = q[GREEN, :2], v[GREEN, :2], q[UPPER, :2], q[UPPER, 2], v[UPPER, 2]
    motor = lambda x: [np.clip(x / level.motors[0].top_speed, -1, 1), 0, 0, 0, 0, 0]  # noqa: E731
    if t == 1:
        memory["g"] = (memory["vy"] - speed[1]) / (2 * STEP)  # the ball starts in free fall, which shows the gravity
    memory["vy"] = speed[1]
    g, r = memory.get("g", -level.gravity[1]), level.body(GREEN).radius

    height = ball[1] - gear[1] - r - level.body(UPPER).radius
    if height > .02 and "landed" not in memory:
        # with an eighth of a turn the gap between two teeth is at the top. Be there when the ball is
        left = (speed[1] + math.sqrt(speed[1] ** 2 + 2 * g * height)) / g
        want = max(EIGHTH - angle, 0) / max(left, .05) if angle < p.free else 0
        hurry = p.push * max(want - spin, 0) if want else 0
        return motor(max(-want - hurry, -20 * (q[LOWER, 2] + p.stop)))
    memory["landed"] = True

    if ball[0] < gear[0] - .1 and math.hypot(*speed) < p.rest:
        memory["rested"] = True
    if "rested" not in memory:
        return motor(p.hold * (-p.stop - q[LOWER, 2]))

    want = p.slow
    corners = [q[i, :2] + [math.cos(q[i, 2]) * a - math.sin(q[i, 2]) * b, math.sin(q[i, 2]) * a + math.cos(q[i, 2]) * b]
               for i in TEETH for a, b in level.body(i).corners]
    corner = min(corners, key=lambda c: math.hypot(*(ball - c)))
    if ball[0] < corner[0] - p.edge:
        def error(w):
            return max(abs(landing(ball, speed, gear, corner, w, g, level) - p.aim), p.dead) + p.cost * abs(w - spin)
        want = min(p.roll + np.linspace(-1, 1, 17) * p.reach, key=error)
    return motor(-p.turn * want - p.gain * (want - spin))
