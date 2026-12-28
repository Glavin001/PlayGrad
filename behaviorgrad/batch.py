"""The same program on thousands of states at once, compiled by JAX.

Every way through the author's code runs once while compiling. Each row of the batch then takes the way that its own numbers call for.
A batch is a dict with one array per field, and "stage" as a number: the stages in order, then WIN, then LOSE.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from .number import Num, Pick, every, lift, nearest, plain
from .program import LOSE, WIN, Choice, Count, Many, Thing, task


def _choose(paths, value):
    """The value of the way that is really taken."""
    out = None
    for p in reversed(paths):
        new = value(p)
        if out is None:
            out = new
        else:
            taken = functools.reduce(jnp.logical_and, (f.truth == answer for f, answer in p.asked), jnp.bool_(True))
            out = jax.tree.map(lambda a, b: jnp.where(taken, a, b), new, out)
    return out


class Batch:
    def __init__(self, program):
        t = self.task = task(program)
        if odd := [k for k, v in t.fields.items() if isinstance(v, Thing)]:
            raise TypeError(f"{odd[0]} is a bg.Thing, which JAX cannot hold")
        self.names = t.stages + [WIN, LOSE]
        self.win, self.lose = len(t.stages), len(t.stages) + 1
        self.width = len(jax.eval_shape(self._see, self._row(t.start())))
        # state, move number or controls, random key (or None if nothing is random)
        self.step = jax.vmap(lambda *a: self._step(*a)[0], (0, 0, 0))
        self.step_and_cost = jax.vmap(self._step, (0, 0, 0))
        self.all_steps = jax.vmap(lambda s, key: [self._step(s, i, key) for i in range(len(t.moves))], (0, 0))
        self.allowed, self.ahead, self.see = (jax.jit(jax.vmap(f)) for f in (self._allowed, self._ahead, self._see))

    # Between single states and batches

    def _row(self, state):
        row = {k: jnp.asarray(np.array(v.code(getattr(state, k)), _type(v))) for k, v in self.task.fields.items()}
        return row | dict(stage=jnp.int32(self.names.index(state.stage)))

    def pack(self, states):
        rows = {k: jnp.asarray(np.array([v.code(getattr(s, k)) for s in states], _type(v))) for k, v in self.task.fields.items()}
        return rows | dict(stage=jnp.array([self.names.index(s.stage) for s in states], jnp.int32))

    def unpack(self, batch):
        rows = {k: np.asarray(v).tolist() for k, v in batch.items()}
        states = []
        for i in range(len(rows["stage"])):
            s = object.__new__(self.task.State)
            for k, kind in self.task.fields.items():
                setattr(s, k, _decode(kind, rows[k][i]))
            s._stage = self.names[rows["stage"][i]]
            states.append(s)
        return states

    def player(self, way):
        """A coach, or any function from a state to a move, for a whole batch. Gives numbers of moves, or controls."""
        t = self.task

        def number(said):
            if t.controls:
                return jnp.stack([jnp.clip(jnp.float32(plain(v)), t.controls[k].low, t.controls[k].high) for k, v in t.said(said)])
            return jnp.int32(t.moves.index(t.said(said)))
        none = jnp.zeros(len(t.controls)) if t.controls else jnp.int32(0)

        def one(row):
            out = none
            for i, stage in enumerate(t.stages):
                paths = every(lambda: way(self._wrap(row, stage)))
                out = jnp.where(row["stage"] == i, _choose(paths, lambda p: number(p.result)), out)
            return out
        return jax.vmap(one)

    # One row

    def _wrap(self, row, stage=None):
        s = object.__new__(self.task.State)
        for k, kind in self.task.fields.items():
            setattr(s, k, kind.wrap(row[k], k))
        s._stage = stage
        return s

    def _bare(self, s):
        return {k: jnp.asarray(_bare(kind, getattr(s, k)), _type(kind)) for k, kind in self.task.fields.items()}

    def _act(self, row, move, dice):
        """The fields after a move, and what it costs."""
        s = self._wrap(row)

        def run():
            new = s.copy()
            cost = self.task.actions[move.name](new, **dict(move.args))
            return new, 1 if cost is None else plain(cost)
        return _choose(every(run, dice=dice), lambda p: (self._bare(s if p.refused else p.result[0]), jnp.float32(1 if p.refused else p.result[1])))

    def _machine(self, row, read):
        """read(stage, paths) of the stage each row is in."""
        out = jax.tree.map(jnp.asarray, read(WIN, []))
        out = jax.tree.map(lambda a, b: jnp.where(row["stage"] == self.lose, a, b), read(LOSE, []), out)
        for i, stage in enumerate(self.task.stages):
            s = self._wrap(row, stage)

            def run():
                new = s.copy()
                return self.task._advance(new), new
            out = jax.tree.map(lambda a, b: jnp.where(row["stage"] == i, a, b), read(stage, every(run)), out)
        return out

    def _step(self, row, move, key=None):
        def dice(i):
            if key is None:
                raise RuntimeError(f"{self.task.name} uses bg.chance, so a step needs a random key")
            return jax.random.uniform(jax.random.fold_in(key, i))
        if self.task.controls:
            name, = self.task.actions
            args = {k: Num(move[i], 0, (kind.low, kind.high), kind.whole, k) for i, (k, kind) in enumerate(self.task.controls.items())}
            new, cost = self._act(row, _Free(name, args), dice)
        elif isinstance(move, int):
            new, cost = self._act(row, self.task.moves[move], dice)
        else:
            ways = [self._act(row, m, dice) for m in self.task.moves]
            new, cost = jax.tree.map(lambda *v: jnp.stack(v)[move], *ways)
        moved = new | dict(stage=row["stage"])

        def read(stage, paths):
            if not paths:
                return moved
            return _choose(paths, lambda p: self._bare(p.result[1]) | dict(stage=jnp.int32(self.names.index(p.result[0]))))
        after = self._machine(moved, read)
        over = row["stage"] >= self.win
        return jax.tree.map(lambda a, b: jnp.where(over, a, b), row, after), jnp.where(over, 0., cost)

    def _allowed(self, row):
        s = self._wrap(row)
        return jnp.stack([jnp.asarray(_choose(every(lambda: self.task.actions[m.name](s.copy(), **dict(m.args))), lambda p: jnp.bool_(not p.refused)))
                          for m in self.task.moves])

    def _ahead(self, row):
        hops, last = self.task.hops, len(self.task.stages) + 1.

        def read(stage, paths):
            if stage == WIN:
                return jnp.float32(0)
            left = hops.get(stage)
            if stage == LOSE or left is None:
                return jnp.float32(last)
            d = nearest([p for p in paths if hops.get(p.result[0], last) < left])
            return jnp.float32(left - 1 + d / (1 + d))
        return self._machine(row, read)

    def _see(self, row):
        """Numbers for a neural network: ranges become -1 to 1, open counts their logarithm, options one column each, and the stage."""
        s = self._wrap(row)
        seen = _choose(every(lambda: self.task.view(s.copy())), lambda p: jnp.concatenate([jnp.atleast_1d(_feature(v)) for v in p.result]))
        stage = jax.nn.one_hot(row["stage"], len(self.task.stages)) if len(self.task.stages) > 1 else jnp.zeros(0)
        return jnp.concatenate([seen, stage])


class _Free:
    def __init__(self, name, args): self.name, self.args = name, args


def _feature(v):
    if isinstance(v, Pick):
        return jax.nn.one_hot(v.v, len(v.options))
    v = lift(v)
    x = jnp.asarray(v.v, jnp.float32)
    if v.span and v.span[1] > v.span[0]:
        return 2 * (x - v.span[0]) / (v.span[1] - v.span[0]) - 1
    return jnp.sign(x) * jnp.log1p(jnp.abs(x)) if v.whole else x


def _type(kind):
    return _type(kind.kind) if isinstance(kind, Many) else np.int32 if isinstance(kind, (Count, Choice)) else np.float32


def _bare(kind, value):
    if isinstance(kind, Many):
        return jnp.stack([jnp.asarray(_bare(kind.kind, v), _type(kind)) for v in value])
    if isinstance(kind, Choice) and not isinstance(value, Pick):
        return kind.options.index(value)
    return value.v if isinstance(value, Pick) else plain(value)


def _decode(kind, value):
    if isinstance(kind, Many):
        return [_decode(kind.kind, v) for v in value]
    return kind.options[value] if isinstance(kind, Choice) else value


@functools.lru_cache(maxsize=None)
def batch(program):
    return Batch(program)
