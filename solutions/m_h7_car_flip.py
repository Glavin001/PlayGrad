"""A car on two driven wheels faces the green box with its hazard wheel in front and its goal wheel behind. Lift the front with the front thruster and tip
the car over backward about its goal wheel. The hazard wheel slides down the left wall and lands behind, the goal wheel is in front,
and the car rolls right on its back into the box."""
import numpy as np

PARAMS = dict(lift=1.,   # upward thrust as a share of the car's weight: enough to raise the front, not enough to fly
              down=4.,   # share taken off per unit of height and per 5 units/s of rise of the goal wheel, to keep it on the floor
              tip=1.,    # stop the thrust and start to roll above this angle, in rad. The wheels' reaction and the spin finish the flip
              speed=1.,  # wanted speed toward the box
              gain=2.)   # how strongly the wheels correct a wrong speed
WINS = .9
CAR, GREEN, HAZARD, GOAL, FLOOR = 4, 5, 6, 7, .4


def act(t, q, v, level, memory, p):
    angle = q[CAR, 2]
    front = max(level.thrusters, key=lambda x: x.at[0])  # it turns the car about the goal wheel more than it lifts it
    full = level.body(CAR).mass * front.acceleration
    weight = -level.gravity[1] * sum(level.body(i).mass for i in (CAR, HAZARD, GOAL))
    rise = max(q[GOAL, 1] - FLOOR - level.body(GOAL).radius + .2 * v[GOAL, 1], 0)
    tipped = angle > p.tip
    push = 0. if tipped else p.lift * weight * (1 - p.down * rise) / (full * max(np.cos(angle), .1))
    speed = p.speed * np.sign(q[GREEN, 0] - q[GOAL, 0]) if tipped else 0.
    # +1 spins the wheels counter-clockwise, which rolls the car left
    return [np.clip(p.gain * (v[GOAL, 0] - speed), -1, 1), 0, 0, 0, np.clip(push, 0, 1), 0]
