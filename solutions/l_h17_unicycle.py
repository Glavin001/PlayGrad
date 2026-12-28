"""The green ball is the head of a pole on one driven wheel, and the goal hangs at head height on the right. Balance the pole and ride to the goal.

The motor is a stiff speed servo and gravity is weak, so a hard command only spins the wheel on the spot. So the wheel is told to roll as fast as it
already travels, plus a small extra that sets the push on the floor and stays below what the grip can hold.
"""
import numpy as np

PARAMS = dict(speed=1.5,  # wanted speed to the goal. The motor tops out at 1.9
              lean=.84,   # extra wheel speed (rad/s) per radian that the pole leans
              rate=.66,   # and per rad/s of leaning speed
              late=.35,   # and per unit/s of wrong speed. Too slow: first roll back a little, so that the pole leans to the goal
              grip=.24,   # largest extra. The floor holds about .26
              fly=6.,     # in the air: change of wheel speed per rad/s of wrong leaning speed
              back=1.,    # in the air: wanted leaning speed back to upright per radian
              lent=.08,   # leaning speed that comes back per rad/s of wheel slip once the wheel grips again
              fall=1.5,   # 1/s, how fast a free pole falls: lean + leaning speed / fall is where it would have to be caught
              safe=.55,   # radians of that which the gentle push can catch
              save=20.)   # beyond it: extra wheel speed per radian. The wheel slips, and its spin-up holds the pole meanwhile
WINS = .9
FLOOR, GOAL, POLE, WHEEL, GREEN = 0, 5, 4, 12, 13


def act(t, q, v, level, memory, p):
    motor, wheel, floor = level.motors[0], level.body(WHEEL), level.body(FLOOR)
    arm, slide = q[GREEN, :2] - q[WHEEL, :2], v[GREEN, :2] - v[WHEEL, :2]
    lean, rate = np.arctan2(arm[0], arm[1]), (slide[0] * arm[1] - slide[1] * arm[0]) / (arm @ arm)
    speed = p.speed * np.sign(q[GOAL, 0] - q[GREEN, 0])
    height = q[WHEEL, 1] - wheel.radius - floor.start[1] - max(c[1] for c in floor.corners)
    clockwise = -v[WHEEL, 2]
    if height > .003:  # The wheel starts .014 inside the floor and hops. Its spin turns the pole the other way, also without grip.
        clockwise += p.fly * (rate + p.back * lean)
    else:
        # Leaning right: push the floor to the left. The wheel then runs under the head and its reaction turns the pole back.
        rolling = v[WHEEL, 0] / wheel.radius
        calm = rate + p.lent * (clockwise - rolling)
        extra = np.clip(p.lean * lean + p.rate * calm + p.late * (v[WHEEL, 0] - speed), -p.grip, p.grip)
        falling = lean + calm / p.fall
        clockwise = rolling + extra + p.save * (falling - np.clip(falling, -p.safe, p.safe))
    return [np.clip((-clockwise - v[POLE, 2]) / motor.top_speed, -1, 1), 0, 0, 0, 0, 0]
