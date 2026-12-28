"""Green is a lander with two plain legs. Two thrusters under it both lift it, and their difference turns it, so it flies like a drone: it moves sideways only by
leaning. The whole floor is a hazard except for the goal plate, which lies almost flush with it.

So the lander leans toward the plate, brakes by leaning back, and sinks only as far as it is above the plate. The feet reach just as low as the bottom of green,
so it comes down nearly level to bring green itself onto the plate."""
import math

import numpy as np

PARAMS = dict(speed=1.5,  # fastest wanted flight sideways in units/s
              near=1.5,   # wanted speed sideways per unit of distance, in 1/s
              push=3.,    # sideways acceleration per unit/s of wrong speed
              lean=.4,    # largest lean in rad
              sink=1.2,   # fastest wanted descent in units/s, at half of it some games run out of time
              cone=3.,    # height that the lander keeps above the plate per unit of distance to its middle
              top=3.8,    # but never higher than this, to stay clear of the ceiling
              lift=6.,    # upward acceleration per unit/s of wrong speed
              stiff=60.,  # turning acceleration per rad of wrong lean
              damp=14.)   # turning acceleration per rad/s of spin
WINS = .9
GOAL, GREEN = 4, 8


def act(t, q, v, level, memory, p):
    parts = [b for b in level.bodies if b.moves]
    mass = sum(b.mass for b in parts)
    centre = sum(b.mass * np.array(b.start[:2]) for b in parts) / mass
    inertia = sum(b.inertia + b.mass * np.sum((np.array(b.start[:2]) - centre) ** 2) for b in parts)
    middle = centre - level.body(GREEN).start[:2]  # centre of mass, seen from green
    x, y, angle = q[GREEN]
    vx, vy, spin = v[GREEN]
    away = q[GOAL, 0] - x
    # sideways: wanted speed, then wanted acceleration, then the lean that gives it
    side = p.push * (np.clip(p.near * away, -p.speed, p.speed) - vx)
    height = min(q[GOAL, 1] + p.cone * max(abs(away) - .1, 0), p.top)  # sinks onto the plate only above it
    up = p.lift * (np.clip(2 * (height - y), -p.sink, p.sink) - vy) - level.gravity[1]
    lean = np.clip(math.atan2(-side, max(up, 5)), -p.lean, p.lean)
    turn = p.stiff * (lean - angle) - p.damp * spin
    # share the lift and the turn among the thrusters; the turn comes first when they saturate
    lift, twist, inputs = [], [], []
    for f in level.thrusters:
        force = f.acceleration * level.body(f.body).mass
        arm = np.array(f.at) - middle
        lift.append(force * math.sin(f.angle) / mass)
        twist.append(force * (arm[0] * math.sin(f.angle) - arm[1] * math.cos(f.angle)) / inertia)
        inputs.append(f.input)
    both = np.clip(up / max(math.cos(angle), .5) / sum(lift), 0, 1)
    split = np.clip(turn / abs(twist[1] - twist[0]), -.5, .5)
    both = np.clip(both, abs(split), 1 - abs(split))
    u = np.zeros(6)
    for i, a in zip(inputs, twist):
        u[i] = both + split * np.sign(a)
    return u
