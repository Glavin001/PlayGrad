"""Steps to win for continuous worlds that are too large for a grid: try many plans in the real program and keep the best.

The slope of a distance only knows what helps right now, so it runs into every trap. A plan that wins has really been played,
so its length is a true bound: the win can be had in that many steps, or fewer. An option after which no plan won counts as taking longer than a whole game.
"""
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from .batch import batch
from .program import Real
from .solve import GAMMA, Teacher, TooLarge


def _dice(b, rows, options):
    try:
        jax.eval_shape(lambda r: b.step(r, options[:1], None), rows)
    except RuntimeError:
        return True
    return False


class Tries(Teacher):
    """plans: how many are tried for every option, in each of `rounds` rounds. Each round draws around the best plans of the one before.
    pieces: a plan holds its controls still for a while, which makes long moves in one direction likely."""
    kind, complete = "estimated", False

    def __init__(self, program, plans=128, rounds=4, pieces=8, settings=None, seed=0):
        super().__init__(program)
        t = self.task
        if not t.controls or not all(isinstance(k, Real) for k in t.controls.values()):
            raise TooLarge("plans can only be tried out for actions with continuous controls")
        self.batch, self.moves, self.key = batch(program), t.settings(settings or (5 if len(t.controls) == 1 else 3)), jax.random.key(seed)
        self.plans, self.rounds, self.pieces, self.far = plans, rounds, pieces, t.limit or 100
        self.low, self.high = (np.array([getattr(k, e) for k in t.controls.values()], np.float32) for e in ("low", "high"))
        self.options = jnp.array([[float(v) for _, v in m.args] for m in self.moves], jnp.float32)
        if _dice(self.batch, self.batch.pack([t.start()]), self.options):
            raise TooLarge("plans cannot be tried out where there are dice")

    @functools.partial(jax.jit, static_argnums=0)
    def _search(self, rows, key):
        """rows: n states. Returns for each the steps to its best win (far + 1: none found) and the plan."""
        b, n, d, far = self.batch, len(rows["stage"]), len(self.low), self.far
        size = -(-far // self.pieces)
        many = {k: jnp.repeat(v, self.plans, 0) for k, v in rows.items()}

        def play(plans):  # (n, plans, pieces, controls)
            flat = plans.reshape(n * self.plans, self.pieces, d)
            def go(s, i):
                s = b.step(s, flat[:, i // size], None)
                return s, (s["stage"] == b.win, jnp.where(s["stage"] == b.lose, 1e3, b.ahead(s)))
            _, (won, left) = jax.lax.scan(go, many, jnp.arange(far))
            first = jnp.where(won.any(0), won.argmax(0) + 1, far + 1)
            return first.reshape(n, -1), (first + left.min(0) / 1e3).reshape(n, -1)  # among plans that do not win: the closest call

        middle, wide = jnp.broadcast_to((self.low + self.high) / 2, (n, self.pieces, d)), jnp.broadcast_to((self.high - self.low) / 2, (n, self.pieces, d))
        best = (jnp.full(n, jnp.inf), middle)
        def turn(c, key):
            middle, wide, (top, plan) = c
            plans = jnp.clip(middle[:, None] + wide[:, None] * jax.random.normal(key, (n, self.plans, self.pieces, d)), self.low, self.high)
            plans = plans.at[:, 0].set(plan)
            _, score = play(plans)
            good = jnp.argsort(score, 1)[:, :max(4, self.plans // 16)]
            chosen = jnp.take_along_axis(plans, good[:, :, None, None], 1)
            new = jnp.take_along_axis(score, good[:, :1], 1)[:, 0]
            better = new < top
            return (chosen.mean(1), chosen.std(1) + .05 * (self.high - self.low) / 2, (jnp.where(better, new, top), jnp.where(better[:, None, None], chosen[:, 0], plan))), None
        (_, _, (top, plan)), _ = jax.lax.scan(turn, (middle, wide, best), jax.random.split(key, self.rounds))
        return jnp.floor(top), plan

    def search(self, rows):
        n = len(rows["stage"])
        self.key, key = jax.random.split(self.key)
        self.cost += n * self.plans * self.rounds * self.far
        steps, plan = self._search(rows, key)
        return np.asarray(steps), np.asarray(plan)

    def worths(self, rows):
        """GAMMA to the power of the steps to win after every setting, for a batch: (states, settings). All 0: no win found at all."""
        n, m = len(rows["stage"]), len(self.moves)
        many = {k: jnp.repeat(v, m, 0) for k, v in rows.items()}
        after, paid = self.batch.step_and_cost(many, jnp.tile(self.options, (n, 1)), None)
        steps, _ = self.search(after)
        stage = np.asarray(after["stage"])
        total = np.asarray(paid) + np.where(stage == self.batch.win, 0, steps)
        found = ((stage == self.batch.win) | (steps <= self.far)).reshape(n, m)
        worth = np.where(stage == self.batch.lose, 0., GAMMA ** total).reshape(n, m)
        return np.where(found.any(1, keepdims=True), worth, 0.).astype(np.float32)

    def after(self, state, move):
        rows, paid = self.batch.step_and_cost(self.batch.pack([state]), jnp.array([[float(v) for _, v in move.args]], jnp.float32), None)
        return float(paid[0]) + self._from(rows)

    def steps(self, state): return self._from(self.batch.pack([state]))

    def _from(self, rows):
        if (stage := int(rows["stage"][0])) >= self.batch.win:
            return 0. if stage == self.batch.win else math.inf
        steps = float(self.search(rows)[0][0])
        return steps if steps <= self.far else math.inf

    def way(self, state, most=None):
        """The best plan found from here, as moves. It wins when it is played, or it is None."""
        steps, plan = self.search(self.batch.pack([state]))
        if steps[0] > self.far:
            return None
        size, (name,) = -(-self.far // self.pieces), self.task.actions
        return [self.task.move(name, **{k: float(v) for k, v in zip(self.task.controls, plan[0, i // size])}) for i in range(int(steps[0]))]
