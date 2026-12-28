"""The green plate carries a turning thruster. Point it toward the goal and partly up, so that it pulls the plate along and takes weight off the floor."""
import math

PARAMS = dict(lift=.7,     # climb of the thrust above level, rad: up reduces friction, and 2 N of thrust cannot lift the 2.5 N craft
              gain=1.5,    # motor command per radian of pointing error
              damp=.15,    # motor command per rad/s of thruster spin
              within=.8)   # thrust only when the pointing error is below this, rad
WINS = .9
PLATE, THRUSTER, GOAL = 4, 5, 6


def act(t, q, v, level, memory, p):
    left = q[GOAL, 0] < q[PLATE, 0]
    wanted = math.pi - p.lift if left else p.lift
    points = q[THRUSTER, 2] + level.thrusters[0].angle
    error = math.remainder(wanted - points, 2 * math.pi)
    motor = p.gain * error - p.damp * v[THRUSTER, 2]
    return [motor, 0, 0, 0, float(abs(error) < p.within), 0]
