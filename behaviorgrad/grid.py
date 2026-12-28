"""Steps to win for worlds with a few continuous quantities: values on a grid, read between its points. An estimate that gets better with more cells.

It finds detours by itself. In the run-up task it backs away from the door without being told that this is a stage.
The number of cells grows with every quantity, so this ends at three of them, or four with more cells.
"""
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np

from .batch import batch
from .program import Real
from .solve import GAMMA, Teacher, TooLarge, _steps


class Grid(Teacher):
    kind = "estimated"

    def __init__(self, program, cells=20_000, settings=5):
        super().__init__(program)
        t, b = self.task, batch(program)
        self.batch, self.moves = b, t.settings(settings)
        fixed, free = 1, []
        for k, kind in t.fields.items():
            if isinstance(kind, Real) and None not in (kind.low, kind.high):
                free.append(k)
            elif (values := kind.values()) is not None:
                fixed *= len(values)
            else:
                raise TooLarge(f"{k} has no range, so it cannot be put on a grid. Declare one, for example bg.{type(kind).__name__}(0, 10)")
        each = int((cells / fixed / len(t.stages)) ** (1 / max(1, len(free))))
        if free and each < 12:
            raise TooLarge(f"{t.name} has too many quantities for a grid of {cells} cells")
        each = min(each, 601) if free else 1
        self.axes = {k: np.linspace(kind.low, kind.high, each) if k in free else np.array([kind.code(v) for v in kind.values()]) for k, kind in t.fields.items()}
        self.free, self.shape = free, tuple(len(a) for a in self.axes.values())
        mesh = np.meshgrid(np.arange(len(t.stages)), *self.axes.values(), indexing="ij")
        rows = {k: jnp.asarray(m.ravel(), jnp.float32 if k in free else jnp.int32) for k, m in zip(("stage", *self.axes), mesh)}
        try:
            ways = [(self._nodes(r), GAMMA ** cost) for r, cost in self._ahead_of(rows)]
        except RuntimeError as e:
            raise TooLarge(f"a grid does not average over dice ({e})") from None
        self.cost = mesh[0].size * len(self.moves)

        def sweep(worth):
            return jnp.stack([delay * self._read(worth, n) for n, delay in ways]).max(0).reshape(worth.shape)

        @jax.jit
        def settle():
            def go(c): new = sweep(c[0]); return new, jnp.abs(new - c[0]).max(), c[2] + 1
            return jax.lax.while_loop(lambda c: (c[1] > 1e-7) & (c[2] < 3000), go, (jnp.zeros(mesh[0].shape), jnp.inf, 0))
        self.worth, _, self.sweeps = settle()

    def _ahead_of(self, rows):
        """The states after every setting, and what it costs."""
        n = len(rows["stage"])
        if self.task.controls:
            return [self.batch.step_and_cost(rows, jnp.broadcast_to(jnp.array([float(v) for _, v in m.args]), (n, len(m.args))), None) for m in self.moves]
        return self.batch.all_steps(rows, None)

    def _nodes(self, rows):
        """The grid points around each state, with their weights."""
        low, part = [], []
        for k, axis in self.axes.items():
            if k in self.free:
                at = (jnp.clip(rows[k], axis[0], axis[-1]) - axis[0]) / (axis[1] - axis[0])
                i = jnp.clip(jnp.floor(at), 0, len(axis) - 2).astype(jnp.int32)
                low.append(i)
                part.append(at - i)
            else:
                low.append(jnp.clip(rows[k] - int(axis[0]), 0, len(axis) - 1))
                part.append(None)
        return rows["stage"], low, part

    def _read(self, worth, nodes):
        stage, low, part = nodes
        inside = jnp.minimum(stage, self.batch.win - 1)
        total = 0.
        for corner in itertools.product(*((0,) if p is None else (0, 1) for p in part)):
            weight = 1.
            for c, p in zip(corner, part):
                weight = weight * (1. if p is None else p if c else 1 - p)
            total = total + weight * worth[(inside, *(i + c for i, c in zip(low, corner)))]
        return jnp.where(stage == self.batch.win, 1., jnp.where(stage == self.batch.lose, 0., total))

    @functools.partial(jax.jit, static_argnums=0)
    def worths(self, rows):
        """GAMMA to the power of the steps to win after every setting, for a batch: (states, settings)."""
        return jnp.stack([GAMMA ** cost * self._read(self.worth, self._nodes(r)) for r, cost in self._ahead_of(rows)], 1)

    def steps(self, state):
        return _steps(float(self._read(self.worth, self._nodes(self.batch.pack([state])))[0]))

