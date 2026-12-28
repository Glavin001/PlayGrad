"""Two links hang from a fixed block, green is the ball at the free end, and it must touch the goal above the block. Only the shoulder has a motor, and it is too weak to
lift the pendulum in one go. The elbow is loose and bends 45 degrees each way.

So the motor pumps like someone on a swing: it always pushes the upper link the way it is going, and turns round only when that link has come to rest on the side to
which it was pushed. Every push then adds energy, and the swings grow until green comes over the top.
The motor drives toward a top speed, so it brakes a link that already falls faster than that. An input of zero lets the link coast instead and keeps the energy."""
import numpy as np

PARAMS = dict(rest=.2)  # the upper link counts as at rest below this spin in rad/s. Anything from .05 to .5 wins all cases in both games
WINS = .9
UPPER = 5


def act(t, q, v, level, memory, p):
    motor = level.motors[0]
    angle, spin = q[UPPER, 2], v[UPPER, 2]
    way = memory.setdefault("way", 1. if spin >= 0 else -1.)
    if way * angle > 0 and way * spin < p.rest:  # out on the side of the push, and no longer rising
        way = memory["way"] = -way
    u = np.zeros(6)
    u[motor.input] = way if way * spin < motor.top_speed else 0
    return u
