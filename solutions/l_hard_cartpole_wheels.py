"""The green pole stands on a cart with two driven wheels, between deadly floor and side posts. Keep it up and near the start to the last decision.

The goal hangs at height 4.64. The pole's tip reaches 1.31 above its hinge, so the cart would have to climb to 3.33, and nothing on it pushes upward. The goal
does not move in the authors' own recording of this level either (images/cartpole.gif in Kinetix): their agent balances until time runs out."""
import numpy as np

PARAMS = dict(lean=8.,    # motor per radian that the pole leans from its wanted angle
              rate=1.2,   # motor per rad/s of leaning speed
              place=.06,  # radians of lean wanted per unit away from the start
              drift=.08)  # radians of lean wanted per unit/s of the cart's speed
WINS = .9
BALANCE = True
CART, POLE = 4, 5


def act(t, q, v, level, memory, p):
    lean, rate = -q[POLE, 2], -v[POLE, 2]  # positive to the right
    away = q[CART, 0] - level.body(CART).start[0]
    wanted = np.clip(-p.place * away - p.drift * v[CART, 0], -.15, .15)
    # Leaning right: roll right, so -1. The cart then runs under the pole.
    return [np.clip(-p.lean * (lean - wanted) - p.rate * rate, -1, 1), 0, 0, 0, 0, 0]
