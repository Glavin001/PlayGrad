"""The goal lies on the left end of a seesaw, and the green post stands to the right of the seesaw. Roll the ball off the left side of the post.
It falls on the free right end and throws the goal in an arc to the right, over the seesaw and against the post. Right of the post waits the same seesaw with a hazard."""
import numpy as np

PARAMS = dict(sunk=.2)  # the ball has left the post when it is this far (about its radius) below its start; .1 to .3 wins every case
WINS = .9
BALL, PUSH_LEFT = 14, 5  # the thruster turns with the ball, so it pushes left only while the ball is still on the post


def act(t, q, v, level, memory, p):
    u = np.zeros(6)
    u[PUSH_LEFT] = q[BALL, 1] > level.body(BALL).start[1] - p.sunk
    return u
