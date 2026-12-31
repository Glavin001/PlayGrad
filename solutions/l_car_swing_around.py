"""The goal ball lies on the shelf below the car's shelf, but the way down is on the far side of a fixed post. A bar stands on two swinging arms next to the car's shelf. Only
the bar is solid: the arms and the plate that they turn on touch nothing. The bar always stays level and swings over the top, round to the right and down, until it stops
against the end of the lower shelf. It gets there faster than the car can fall.

So the car sends the bar off, then drops into its path. It first lets the bar settle against the post, so that every game goes on from the same state. It drives onto the
bar and brakes: the wheels push the bar to the right and the car back to the left. The car then waits, nose over the edge, and works out from the bar's angle and spin when the
bar will come round. It lets go at the moment that makes both arrive together. The bar catches the car near the bottom and throws it left onto the lower shelf, where
it drives on to the ball."""
import math

import numpy as np

PARAMS = dict(start=1.2,   # the car waits here until the bar leans still against the post
              go=.8,       # speed onto the bar
              brake=1.46,  # the car brakes here, with its front wheel well on the bar. 1.42 often does not tip the bar
              edge=1.36,   # it backs up to here and holds. The shelf ends at 1.449
              hold=6.,     # how firmly it holds there, in input per unit. 20 shakes the car, and every fall is then different
              swing=9.5,   # the bar's angular acceleration is this times sin(angle from the top), from the weight of the arms and the bar
              meet=2.2,    # bar angle at which the car should be about 2.1 high. The bar catches cars that are .1 higher or lower
              drop=.83,   # seconds from letting go to that height, for a car that stands still. This is the number that matters, .82 to .835 works
              tilt=.14, lead=.12, spin=.027,  # a car that already tips, moves or turns over the edge gets there sooner by this much per rad, unit/s, rad/s
              off=.4)      # wheel drive over the edge. More throws the car too far right, less makes it slide off late
WINS = .8  # both games win all 17 cases, but the catch is chaotic: with drop between .82 and .835 PlayGrad wins 13 to 16 of the 16 varied ones
CAR, BAR = 6, 9
PIVOT, ARM, WHEEL = (1.948, 2.397), 1.3135, .141


def roll(speed):  # input that makes the wheels roll at this speed, right is positive. An input of +1 turns them counter-clockwise, to the left, at 12 rad/s
    return np.clip(-speed / WHEEL / 12, -1, 1)


def time_to(meet, angle, rate, swing):  # seconds until the falling bar reaches the angle meet, from its energy
    steps = np.linspace(angle, meet, 41)
    middle = (steps[1:] + steps[:-1]) / 2
    rates = np.sqrt(np.maximum(rate ** 2 + 2 * swing * (math.cos(angle) - np.cos(middle)), .01))
    return np.sum((meet - angle) / 40 / rates)


def act(t, q, v, level, memory, p):
    x, y, pitch = q[CAR]
    right, up = q[BAR, 0] - PIVOT[0], q[BAR, 1] - PIVOT[1]
    angle = math.atan2(right, up)  # 0 at the top, positive to the right
    rate = (v[BAR, 0] * up - v[BAR, 1] * right) / ARM ** 2
    leans = angle < -.095 and abs(rate) < .05
    now = memory.get("now", "wait")

    if now == "wait" and leans and abs(x - p.start) < .05:
        now = "push"
    if now == "push" and x > p.brake:
        now = "hold"
    if now == "wait" and angle > .03 and rate > 0:
        now = "hold"
    if now == "hold" and angle < 0 and rate <= 0 and x < p.edge + .03:
        now = "wait"  # the bar did not tip, try again
    left = 9.  # seconds until the bar comes round
    if .02 < angle < p.meet and rate > 0:
        left = time_to(p.meet, angle, rate, p.swing)
    elif abs(angle) > 1:
        left = 0.
    spare = left - (p.drop + p.tilt * (pitch + .05) - p.lead * v[CAR, 0] + p.spin * np.clip(v[CAR, 2], -1.5, 1.5))
    if now == "hold" and spare < 0:
        now = "fall"
    memory["now"] = now

    if now == "wait":
        u = roll(3 * (p.start - x))
    elif now == "push":
        u = roll(p.go)
    elif now == "hold":
        u = np.clip(p.hold * (x - p.edge), -1, 1)
        part = max(0, 1 - 30 * spare)  # let go within a decision, not only between two
        u += part * (-p.off - u)
    else:
        u = -p.off if y > 3.5 else 0 if y > 3 else 1  # the wheels already turn to the left when the bar arrives
    return [u, 0, 0, 0, 0, 0]
