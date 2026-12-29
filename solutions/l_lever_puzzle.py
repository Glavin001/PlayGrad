"""A pit lies between the green wheel and the goal. The big ball on the upper shelf is as wide as the pit, so it can fill it like a cork.
The car first drives left, away from the goal, and strikes the low end of the hanging lever. The short top end knocks the ball, which rolls along the shelf,
falls off its right end and drops into the pit. The car waits beside the pit and then drives over the ball to the goal.

The ball rolls slowly, so a hard strike saves the time that the car needs later. But the car hits the lever only 0.2 before the shelf ends behind it.
So it goes at full power until the lever is about to meet the ball, and brakes with full power then: the moving lever still delivers the blow."""
import numpy as np

PARAMS = dict(run_up=1.4,      # start the strike only from the right of this x, so that the car has some speed at the lever
              rolling=.1,      # a slower ball counts as at rest and needs a strike
              contact=-.075,   # lever angle at which its top meets the ball
              turn=1.06,       # brake here at the latest. The rear wheel leaves the shelf when the car is at 1.0
              wait=1.55,       # place to wait for the ball, with room to gain speed before the pit
              start=3.3,       # leave the waiting place when the ball has fallen to this height, about at the mouth of the pit
              hold=1.9,        # but go no further than this
              filled=2.85,     # before the ball is this low, which means it is in the pit
              grip=6.,         # wanted speed per unit of distance to the waiting place
              fast=1.7,        # rolling speed at the motor's top speed
              gain=3.)         # how strongly the wheels correct a wrong speed
WINS = .9
LEVER, CAR, BALL = 5, 6, 14


def act(t, q, v, level, memory, p):
    x, height = q[CAR, 0], q[BALL, 1]
    soon = q[LEVER, 2] + v[LEVER, 2] / 30  # lever angle one decision ahead
    if memory.get("strike"):
        memory["strike"] = soon > p.contact and x > p.turn
    else:
        on_the_left = q[BALL, 0] < level.body(BALL).start[0] + .2  # the lever can still reach the ball
        memory["strike"] = x > p.run_up and on_the_left and v[BALL, 0] < p.rolling
    if memory["strike"]:
        return [1, 0, 0, 0, 0, 0]  # +1 spins the wheels counter-clockwise, which rolls the car left
    if height < p.start and (x < p.hold or height < p.filled):
        return [-1, 0, 0, 0, 0, 0]
    want = np.clip(p.grip * (p.wait - x), -p.fast, p.fast)
    return [np.clip(p.gain * (v[CAR, 0] - want), -1, 1), 0, 0, 0, 0, 0]
