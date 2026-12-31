"""The big ball rolls against the left wall and shuts the green box in behind it. The goal ball is thrown right, and its thruster sits on its rim and pushes through its centre.
So wait until the ball is back on the floor, roll it until the thruster is almost underneath, then jump over the big ball and fall onto the green box."""
import math

import numpy as np

PARAMS = dict(aim=.3,       # lean of the push at the place to roll to, rad left of straight up
              creep=.3,     # speed to the left there, which gives the ball the spin that the jump needs
              brake=2.,     # planned braking on the way there, units/s^2, well below what the thruster can do
              hold=.8,      # most lift on the floor, as a share of the weight. More takes the grip away, and the ball slides instead of rolling
              burn=.55,     # seconds that a jump needs the thruster, to foresee how far the ball turns meanwhile
              low=.36,      # mean lean of the push over the jump: with less the ball goes straight up and falls back,
              high=.56,     # with more it flies low into the side of the big ball
              spin=.5,      # least spin to the left at take-off, rad/s, because the push turns the ball to the right
              margin=.12)   # spare distance when passing the big ball
# The bodies start overlapped and burst apart, so a tiny change sends them elsewhere. In PlayGrad the big ball then often rolls towards the goal ball and spoils the first jump,
# and time can run out before the next one. The numbers above were tuned on the 16 varied cases (15 won there, 16 in Kinetix). On 48 other cases it won 39 there and 48 in Kinetix.
WINS = .7
FLOOR, RIGHT, GREEN, BIG, GOAL = 0, 2, 4, 5, 6


def clears(x, y, vx, vy, big, g, r, gap):
    """Does the ball, if it only coasts from here, pass over the big ball to the left wall?"""
    s = np.linspace(0, 2, 121)
    px, py = x + vx * s, y + vy * s - g * s * s / 2
    before = px > r
    if before.all():
        return False
    px, py = px[before], py[before]
    return bool(np.hypot(px - big[0], py - big[1]).min() > gap and py[np.argmin(np.abs(px - big[0]))] > big[1])


def act(t, q, v, level, memory, p):
    (x, y, a), (vx, vy, w), big = q[GOAL], v[GOAL], q[BIG]
    ball, thruster, g = level.body(GOAL), level.thrusters[0], -level.gravity[1]
    r, gap = ball.radius, ball.radius + level.body(BIG).radius
    up, side = math.sin(a + thruster.angle), math.cos(a + thruster.angle)  # direction of the push
    lean = math.atan2(-side, up)  # 0 = the push is straight up, positive = to the left
    floor = q[FLOOR, 1] + level.body(FLOOR).corners[0][1]
    fire = lambda power: [0, 0, 0, 0, float(power), 0]  # noqa: E731
    if x < big[0]:  # past the top of the big ball: just fall. A push would only wedge the ball against the wall
        return fire(0)
    if y - r - floor > .03:  # in the air
        memory["jump"] = False
        if -.5 < lean < 1.1:
            return fire(not clears(x, y, vx, vy, big, g, r, gap + p.margin))
        return fire(abs(vx) > 1 and side * vx < 0 and abs(side) > .5)  # thrown off sideways: slow down before the wall gives the ball a spin

    exposed = q[GREEN, 0] > big[0] + gap  # sometimes the green box is thrown to this side of the big ball: no need to jump, roll to it
    arm = thruster.at[0] * math.sin(thruster.angle) - thruster.at[1] * math.cos(thruster.angle)
    turn = arm * thruster.acceleration * ball.mass / ball.inertia  # the push misses the centre a little, which turns the ball
    mean = lean + w * p.burn / 2 + turn * p.burn ** 2 / 6
    if p.low < mean < p.high and p.spin < w < 3.5 or x - big[0] < gap + .1 and 0 < lean < .8:  # or it leans on the big ball: climb it
        memory["jump"] = True
    memory["jump"] = memory.get("jump", False) and -.5 < lean < 1 and not exposed  # push until the floor is left
    if memory["jump"]:
        return fire(1)

    # A rolling ball turns by distance / r, so the places where the thruster will lean the right way are known
    spots = x + r * (lean - p.aim) + 2 * math.pi * r * np.arange(-3, 4)
    spots = spots[spots < q[RIGHT, 0] + 5 - r]
    free = spots[spots > big[0] + gap + .1]
    way = (free if len(free) else spots[-1:]) - x
    way = way[np.argmin(np.abs(way) + 2 * (way * vx < -.2 * np.abs(way)))]  # nearest, but rather ahead than behind
    want = math.sqrt(2 * p.brake * way) - p.creep if way > 0 else -math.sqrt(4 * p.creep ** 2 - 2 * p.brake * way)
    if 0 < lean < .8 and vx < .02:  # there, and at rest: run up to the left
        want = -2
    if exposed:
        want = math.copysign(1, q[GREEN, 0] - x)
    power = (want - vx) * 10 / (thruster.acceleration * side)
    if power < 0:  # the push points the wrong way. Roll that way until it does not
        power = .5 if abs(vx) < (1.5 if way * vx < 0 else .1) else 0
    return fire(min(power, 1, p.hold * g / (thruster.acceleration * max(up, .01))))
