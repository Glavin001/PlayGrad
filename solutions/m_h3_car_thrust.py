"""A car whose front wheel is green, with a hazard box between it and the goal ball, and a thruster that lifts it at about twice gravity.
Take off, fly over the box, come down on the ball. In the air a nose-down tilt gives speed to the right, and spinning the wheels turns the body the other way."""
import math

import numpy as np

PARAMS = dict(clear=.25,      # gap to keep between the wheels and the top of the box
              speed=1.2,      # wanted speed to the right while flying
              tilt=.4,        # nose-down angle per unit of missing speed
              most=.25,       # largest tilt, small enough that the thruster still lifts and the wheels can still turn the body back
              turn=4., calm=1.,  # wheel command per radian of wrong angle and per rad/s of body spin
              climb=3.,       # wanted climb speed per unit of missing height
              lift=6.)        # wanted acceleration per unit of missing climb speed
WINS = .9
CAR, BOX, REAR, FRONT, GOAL = 4, 5, 6, 7, 8


def act(t, q, v, level, memory, p):
    car, box, wheel = level.body(CAR), level.body(BOX), level.body(REAR).radius
    x, y, angle = q[CAR]
    half = math.hypot(*box.corners[0]) + wheel  # a wheel centre this far from the box centre cannot touch it, whichever way the box is turned
    over = q[BOX, 1] + half + p.clear  # height for flying over the box
    passed = q[REAR, 0] > q[BOX, 0] + half
    ready = y > over - .15 or q[FRONT, 0] < q[BOX, 0] - half - .4  # high enough, or still far from the box
    height = q[GOAL, 1] if passed else over
    speed = p.speed if passed or ready else 0.

    aim = np.clip(p.tilt * (v[CAR, 0] - speed), -p.most, p.most)
    wheels = p.turn * (angle - aim) + p.calm * v[CAR, 2]  # wheels spun counter-clockwise turn the body clockwise
    if passed and y < q[BOX, 1] + .2:
        wheels = -1.  # back on the floor beyond the box: roll right into the ball

    whole = car.mass + sum(level.body(i).mass for i in (REAR, FRONT))
    full = level.thrusters[0].acceleration * car.mass / whole  # what full thrust gives to the car with its wheels
    wanted = p.lift * (p.climb * (height - y) - v[CAR, 1]) - level.gravity[1]
    return [np.clip(wheels, -1, 1), 0, 0, 0, np.clip(wanted / (full * max(math.cos(angle), .3)), 0, 1), 0]
