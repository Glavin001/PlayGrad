"""Green is a ball without gravity. One thruster pushes it right and one pushes it up, both through its middle, so it keeps its angle in free flight. Nothing on board can
slow it down: a speed that was given once stays. But it can always turn by adding speed on the other axis, so it can follow any path that only leads up and right.

The widest such path goes up between the two upper blocks and then right, above both blocks on that side, to the goal. So green flies slowly to the middle of that gap and then to the goal.
In both legs it aims at the lowest velocity that points at the target and has no component below the one it already has."""
import math

import numpy as np

PARAMS = dict(speed=.7,  # least speed in units/s. Slow makes the turn in the gap short, and .7 still arrives in two thirds of the time
              top=3.,    # highest wanted speed in units/s, for when one axis is far too fast
              push=10.)  # acceleration per unit/s of missing speed
WINS = .9
LEFT, RIGHT, GREEN, GOAL = 5, 6, 12, 13  # LEFT and RIGHT are the blocks beside the gap


def act(t, q, v, level, memory, p):
    left = q[LEFT, :2] + [max(a for a, b in level.body(LEFT).corners), min(b for a, b in level.body(LEFT).corners)]    # its lower right corner
    right = q[RIGHT, :2] + [min(a for a, b in level.body(RIGHT).corners), max(b for a, b in level.body(RIGHT).corners)]  # its upper left corner
    gap, goal, green, angle = (left + right) / 2, q[GOAL, :2], q[GREEN, :2], q[GREEN, 2]
    across = np.array([left[1] - right[1], right[0] - left[0]])  # points through the gap, up and to the right
    target = goal if (green - gap) @ across > 0 else gap

    way = (target - green) / math.dist(target, green)
    speed = max([p.speed] + [v[GREEN, i] / way[i] for i in (0, 1) if way[i] > .01])
    push = p.push * (way * min(speed, p.top) - v[GREEN, :2])
    u = np.zeros(6)
    for f in level.thrusters:
        u[f.input] = push @ [math.cos(angle + f.angle), math.sin(angle + f.angle)] / f.acceleration
    return u
