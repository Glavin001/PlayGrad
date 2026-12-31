"""One driven wheel carries a green plate that hangs off-centre on its axle, and the goal is a ball to the left. The ball is as high as the wheel, so a plate that trails
behind never touches it: the plate must arrive in front. It cannot swing past the floor, only over the top. So balance it above the axle like a Segway rider: lean it
toward the goal to speed up, bring it upright at the wanted speed. When the wheel is stopped by the ball, the same rule leans the plate over, onto the ball.
If the roll gets so fast that the motor has no speed left to lift the plate, the plate drops in front and slides along the floor, which slows the wheel and is just as good."""
import math

import numpy as np

PARAMS = dict(speed=.8,   # wanted speed toward the goal
              lean=2.,    # radians of lean per unit of missing speed
              most=1.4,   # largest lean from upright, almost level with the axle but clear of the floor
              turn=6.,    # wanted plate spin per radian of angle error
              grip=2.)    # how hard the motor corrects a wrong plate spin
WINS = .9
PLATE, GOAL, WHEEL = 7, 13, 14


def act(t, q, v, level, memory, p):
    x, y = level.joints[0].at_a                          # the axle in the plate's frame, so the plate's centre lies at -x, -y from it
    up = math.pi / 2 - math.atan2(-y, -x)                # plate angle with its centre straight above the axle
    toward = np.sign(q[GOAL, 0] - q[WHEEL, 0])
    lean = np.clip(p.lean * (toward * p.speed - v[WHEEL, 0]), -p.most, p.most)  # + is to the right
    tilt = (q[PLATE, 2] - up + math.pi) % (2 * math.pi) - math.pi               # 0 is upright, the cut is at the floor
    spin = p.turn * (-lean - tilt)                       # the plate spin that we want
    # The motor sets wheel spin minus plate spin. Asking for the present value gives no torque. Asking for more turns the plate clockwise.
    relative = v[WHEEL, 2] - v[PLATE, 2] + p.grip * (v[PLATE, 2] - spin)
    return [np.clip(relative / level.motors[0].top_speed, -1, 1), 0, 0, 0, 0, 0]
