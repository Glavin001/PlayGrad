"""Green is a ball at the end of a chain of three links that hangs under a lander, and it must touch the goal plate at the other end of a deadly floor. Two thrusters
under the lander both lift it, and their difference turns it, so it flies like a crane: it moves sideways only by leaning, and the ball follows as a pendulum.

So the crane lifts the ball off its plate, carries it slowly to the goal, and lowers it there. Position and height are those of the ball, speed is that of the lander.
A lander that accelerates toward the side where the ball hangs takes the swing out of the chain."""
import math

import numpy as np

PARAMS = dict(speed=.9,   # fastest wanted flight sideways in units/s
              near=1.2,   # wanted speed sideways per unit of distance, in 1/s
              push=2.5,   # sideways acceleration per unit/s of wrong speed
              follow=3.,  # sideways acceleration per unit that the ball hangs off to the side
              lean=.35,   # largest lean in rad
              climb=1.,   # fastest wanted climb or descent in units/s
              clear=.35,  # height of the ball's lower edge above the top of the plates on the way
              cone=2.,    # height that the ball keeps per unit of distance outside the middle of the plate
              lift=6.,    # upward acceleration per unit/s of wrong speed
              stiff=80.,  # turning acceleration per rad of wrong lean
              damp=16.)   # turning acceleration per rad/s of spin
WINS = .9
LANDER, GOAL, GREEN = 8, 9, 12


def act(t, q, v, level, memory, p):
    lander, ball, plate = level.body(LANDER), level.body(GREEN), level.body(GOAL)
    mass = sum(b.mass for b in level.bodies if b.moves and b.id not in (4, GOAL))  # the lander, the chain and the ball
    angle, spin = q[LANDER, 2], v[LANDER, 2]
    away = q[GOAL, 0] - q[GREEN, 0]
    top = q[GOAL, 1] + max(c[1] for c in plate.corners) + ball.radius  # height of a ball that lies on the plate
    # sideways: wanted speed from the distance of the ball, then the acceleration of the lander, then the lean that gives it
    swing = q[GREEN, 0] - q[LANDER, 0]
    side = p.push * (np.clip(p.near * away, -p.speed, p.speed) - v[LANDER, 0]) + p.follow * swing
    # height: carry the ball clear of the plates, then sink inside a cone over the goal, and press on below the top of the plate
    height = top - .1 + min(p.cone * max(abs(away) - .3, 0), p.clear + .1)
    up = p.lift * (np.clip(2 * (height - q[GREEN, 1]), -p.climb, p.climb) - v[LANDER, 1]) - level.gravity[1]
    lean = np.clip(math.atan2(-side, max(up, 5)), -p.lean, p.lean)
    turn = p.stiff * (lean - angle) - p.damp * spin
    # share the lift and the turn among the thrusters; the turn comes first when they saturate
    lift, twist, inputs = [], [], []
    for f in level.thrusters:
        force = f.acceleration * lander.mass
        lift.append(force * math.sin(f.angle) / mass)
        twist.append(force * (f.at[0] * math.sin(f.angle) - f.at[1] * math.cos(f.angle)) / lander.inertia)
        inputs.append(f.input)
    split = np.clip(turn / abs(twist[1] - twist[0]), -.5, .5)
    both = np.clip(up / max(math.cos(angle), .5) / sum(lift), abs(split), 1 - abs(split))
    u = np.zeros(6)
    for i, a in zip(inputs, twist):
        u[i] = both + split * np.sign(a)
    return u
