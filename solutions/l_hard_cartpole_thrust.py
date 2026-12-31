"""The green pole stands on a cart that two thrusters push left and right, between deadly floor and side posts. Keep it up and near the start to the last decision.

This only balances. It is not a win, and it does not show that the level cannot be won. The goal's lower edge is at height 4.54, the pole's tip reaches 1.22 above
its hinge, and level thrusters cannot climb. One thruster pushes 5.0 N against a weight of 4.7 N, so a cart standing on its end could rise slowly, but no way to stand
it up was found that works in both games: the thrusters turn it with .13 Nm, and tipping it over an edge takes about 2.2 Nm."""
import math

import numpy as np

PARAMS = dict(place=1., drift=1., lean=10., rate=1.,  # cost of each error: position, speed, lean, leaning speed
              effort=.1)  # cost of the cart's acceleration
WINS = .9
BALANCE = True
CART, POLE, DECISION = 4, 5, 1 / 30


def gains(level, p):
    """Linear feedback for (position, speed, lean to the right, its rate) that minimises the summed costs. The input is the cart's acceleration."""
    pole, g = level.body(POLE), -level.gravity[1]
    arm = math.hypot(*level.joints[0].at_b)  # from the hinge to the pole's centre
    k = pole.mass * arm / (pole.inertia + pole.mass * arm ** 2)  # leaning acceleration = k (g lean - cart acceleration)
    F = np.zeros((5, 5))
    F[0, 1] = F[1, 4] = F[2, 3] = 1.
    F[3, 2], F[3, 4] = k * g, -k
    E = term = np.eye(5)
    for i in range(1, 12):  # matrix exponential: the exact motion over one decision
        term = term @ F * DECISION / i
        E = E + term
    A, B, Q = E[:4, :4], E[:4, 4:], np.diag([p.place, p.drift, p.lean, p.rate])
    P = Q
    for _ in range(500):  # Riccati equation
        K = np.linalg.solve(p.effort + B.T @ P @ B, B.T @ P @ A)
        P = Q + A.T @ P @ (A - B @ K)
    return K[0]


def act(t, q, v, level, memory, p):
    if not memory:
        memory["gains"] = gains(level, p)
    cart, pole = level.body(CART), level.body(POLE)
    state = [q[CART, 0] - cart.start[0], v[CART, 0], -q[POLE, 2], -v[POLE, 2]]
    wanted = -memory["gains"] @ state
    mass = cart.mass + pole.mass
    grip = .4 * math.hypot(cart.friction, level.body(0).friction) * mass * -level.gravity[1]  # friction of the floor, .4 is the game's base friction
    moving = v[CART, 0] + wanted * DECISION  # where the cart is about to go, so that friction is also overcome from rest
    force = mass * wanted + grip * np.clip(moving / .05, -1, 1)
    push = force / (level.thrusters[0].acceleration * cart.mass)
    return [0, 0, 0, 0, max(-push, 0), max(push, 0)]  # input 4 pushes left, input 5 pushes right
