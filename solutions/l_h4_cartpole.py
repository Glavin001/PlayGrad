"""The green ball is the head of a pole that hinges freely on a cart, and the goal hangs at head height on the right. Balance the pole and drive to the goal.

A cart that speeds up to the right turns the pole to the left. So lean the pole to the goal and speed up just enough to hold that lean, as in the textbook
cart-pole. To get the lean the cart first rolls back a little.
Gravity is weak and so is the grip (friction .4), and the motors are stiff speed servos: a hard command only spins the wheels and makes the cart hop. So the
wheels are told to roll as fast as the cart already travels, plus a little that sets the push on the floor and stays below what the grip can hold.
The cart starts in the air and random openings make it bounce. In the air the wheels cannot push, but what they spin at when they land is a push. So if the
pole needs catching, the wheels spin at full speed the right way before they touch the floor.
"""
import numpy as np

PARAMS = dict(speed=1.3,    # wanted speed to the goal
              gain=.5,      # radians of lean wanted per unit/s of missing speed
              lean=.25,     # largest lean wanted. More, and the head would pass below the goal
              quick=4.,     # 1/s, how fast the pole goes to the wanted lean
              grip=1.5,     # largest acceleration asked for. The floor holds about 1.4
              lead=.067,    # s, the time in which the motors close a gap in speed
              hop=.005,     # a wheel higher than this above the floor is in the air
              trouble=.12)  # radians: lean plus what the leaning speed adds. Beyond it a cart in the air spins its wheels
WINS = .9
FLOOR, CART, POLE, GOAL, GREEN = 0, 4, 5, 6, 14


def act(t, q, v, level, memory, p):
    pole, head, floor = level.body(POLE), level.body(GREEN), level.body(FLOOR)
    hinge = next(np.array(j.at_b) for j in level.joints if (j.a, j.b) == (CART, POLE))
    top = next(np.array(j.at_a) for j in level.joints if j.a == POLE)
    reach, mass = np.array([np.hypot(*hinge), np.hypot(*(top - hinge))]), np.array([pole.mass, head.mass])
    length = (mass @ reach ** 2 + pole.inertia + head.inertia) / (mass @ reach)  # of the point pendulum that swings like pole and head
    fall = -level.gravity[1] / length

    lean, rate, speed = -q[POLE, 2], -v[POLE, 2], v[CART, 0]  # positive to the right
    aim = np.clip(p.gain * (p.speed * np.sign(q[GOAL, 0] - q[GREEN, 0]) - speed), -p.lean, p.lean)
    # lean'' = fall * lean - push / length. This push makes the pole settle at the wanted lean without swinging past it.
    push = length * (fall * lean + p.quick ** 2 * (lean - aim) + 2 * p.quick * rate)

    wheels = [level.body(m.b) for m in level.motors]
    ground = floor.start[1] + max(c[1] for c in floor.corners)
    height = max(q[w.id, 1] - w.radius for w in wheels) - ground
    if height > p.hop and abs(lean + rate / np.sqrt(fall)) > p.trouble:
        return [-np.clip(push / p.grip, -1, 1), 0, 0, 0, 0, 0]  # -1 rolls right
    wanted = speed + p.lead * np.clip(push, -p.grip, p.grip)
    return [np.clip(-wanted / np.mean([w.radius for w in wheels]) / level.motors[0].top_speed, -1, 1), 0, 0, 0, 0, 0]
