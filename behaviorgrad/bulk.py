"""Thousands of different programs at once.

JAX compiles one program for many states. Here the programs differ too, and compiling each of them would take longer than solving it.
So every program becomes data: a list of small operations in one common code, which one compiled machine runs for all of them.

The code is what the author's rules mean, not a measurement of what they do. The author's functions run once, on symbols in place of numbers,
one time for every way through their `if`s. `Rules(program).show()` prints the result.

    solved = bulk.solve([Shop, Workshop, ...])      # solved.far[p, s], solved.next[p, s, move], ...

For games whose fields are whole quantities with a range, whose moves all cost 1 and use no chance, and which have one stage.
A game whose first state already meets the goal counts as won with 0 moves. The other solvers only look after the first move.
"""
import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .number import NEEDS, Fact, every, nearest, plain
from .program import LOSE, WIN, Count, task
from .reading import _names

OPS = "is", "+", "-", "*", "//", "%", "min", "max", ">=", "=="
FAR = 99  # a goal with no distance


class Unfit(TypeError):
    """This program cannot be written in the common code."""


# Symbols: what the author's code runs on

class Sym:
    """A result that is not known yet: line i of a code. Sums that are known are done at once and stay plain numbers."""
    __slots__ = "code", "i"
    __hash__ = None
    __array_priority__ = 2000

    def __init__(self, code, i): self.code, self.i = code, i
    def __array_namespace__(self, api_version=None): return _Symbols
    def __add__(self, o): return self.code.add("+", self, o)
    def __radd__(self, o): return self.code.add("+", o, self)
    def __sub__(self, o): return self.code.add("-", self, o)
    def __rsub__(self, o): return self.code.add("-", o, self)
    def __mul__(self, o): return self.code.add("*", self, o)
    def __rmul__(self, o): return self.code.add("*", o, self)
    def __floordiv__(self, o): return self.code.add("//", self, o)
    def __mod__(self, o): return self.code.add("%", self, o)
    def __neg__(self): return self.code.add("-", 0, self)
    def __abs__(self): return self.code.add("max", self, -self)
    def __ge__(self, o): return self.code.add(">=", self, o)
    def __le__(self, o): return self.code.add(">=", o, self)
    def __gt__(self, o): return 1 - (self <= o)
    def __lt__(self, o): return 1 - (self >= o)
    def __eq__(self, o): return self.code.add("==", self, o)
    def __ne__(self, o): return 1 - (self == o)
    def _no(self, *_): raise Unfit("the common code only has whole numbers and + - * // % min max and comparisons")
    __truediv__ = __rtruediv__ = __pow__ = __rfloordiv__ = __rmod__ = _no
    def __bool__(self): raise Unfit("a symbol has no truth yet")


def _of(op, a, b):
    code = a.code if isinstance(a, Sym) else b.code if isinstance(b, Sym) else None
    return code.add(op, a, b) if code else KNOWN[op](a, b)


class _Symbols:
    """What an array library offers, for symbols"""
    maximum = staticmethod(lambda a, b: _of("max", a, b))
    minimum = staticmethod(lambda a, b: _of("min", a, b))
    where = staticmethod(lambda c, a, b: _where(c, a, b))


KNOWN = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "//": lambda a, b: a // b, "%": lambda a, b: a % b, "min": min, "max": max,
         ">=": lambda a, b: int(a >= b), "==": lambda a, b: int(a == b)}


def _where(c, a, b):
    if not isinstance(c, Sym):
        return a if c else b
    if a is b or not isinstance(a, Sym) and not isinstance(b, Sym) and a == b or isinstance(a, Sym) and isinstance(b, Sym) and a.i == b.i:
        return a
    return b + c * (a - b)


class Code:
    """Lines of (operation, a, b). The first lines are the fields. The same line is only written once."""
    def __init__(self, fields):
        self.fields, self.lines, self.known = fields, [], {}

    def line(self, op, a=0, b=0):
        key = op, a, b
        if key not in self.known:
            self.known[key] = len(self.fields) + len(self.lines)
            self.lines.append(key)
        return Sym(self, self.known[key])

    def field(self, i): return Sym(self, i)
    def place(self, x): return x.i if isinstance(x, Sym) else self.line("is", int(x)).i

    def add(self, op, a, b):
        one, two = isinstance(a, Sym), isinstance(b, Sym)
        if not one and not two:
            return KNOWN[op](a, b)
        for x, known in (a, one), (b, two):
            if not known and x in (math.inf, -math.inf):
                if op in ("min", "max"):
                    return (b if x is a else a) if (x > 0) == (op == "min") else x
                raise Unfit("infinity in a sum")
            if not known and x != int(x):
                Sym._no(None)
        if not two and (b == 0 and op in "+-" or b == 1 and op in ("*", "//")):
            return a
        if not one and (a == 0 and op == "+" or a == 1 and op == "*"):
            return b
        if op == "*" and (not one and a == 0 or not two and b == 0):
            return 0
        if op in ("//", "%") and (two or b == 0):
            raise Unfit("division only by a fixed number")
        a, b = self.place(a), self.place(b)
        if op in ("+", "*", "min", "max", "==") and a > b:
            a, b = b, a
        return self.line(op, a, b)

    def into(self, x, fields):
        """The same result with other values in place of the fields. This is how a goal moves to before a move."""
        if not isinstance(x, Sym):
            return x
        done, n = {}, len(self.fields)

        def go(i):
            if i not in done:
                op, a, b = (None, 0, 0) if i < n else self.lines[i - n]
                done[i] = fields[i] if i < n else a if op == "is" else _of(op, go(a), go(b))
            return done[i]
        return go(x.i)

    def show(self, x):
        if not isinstance(x, Sym):
            return str(x)
        if x.i < len(self.fields):
            return self.fields[x.i]
        op, a, b = self.lines[x.i - len(self.fields)]
        if op == "is":
            return str(a)
        a, b = self.show(Sym(self, a)), self.show(Sym(self, b))
        return f"{op}({a}, {b})" if op in ("min", "max") else f"({a} {op} {b})"


# One program

def _choose(paths, value):
    out = None
    for p in reversed(paths):
        taken = functools.reduce(lambda a, b: a * b, (f.truth if answer else 1 - f.truth for f, answer in p.asked), 1)
        out = value(p) if out is None else _where(taken, value(p), out)
    return out


def _known(x): return int(x) if isinstance(x, bool) else x


class Rules:
    """What one program means: for every move when it is allowed and what every quantity is afterwards, when the game is won, and how far the goal is."""
    def __init__(self, program):
        t = self.task = task(program)
        for k, v in t.fields.items():
            if not isinstance(v, Count) or None in (v.low, v.high):
                raise Unfit(f"{k} is not a whole quantity with a range, for example bg.Count(0, 9)")
        if t.controls or len(t.stages) != 1 or t.setup:
            raise Unfit(f"{t.name} has continuous controls, more than one stage or a setup")
        self.names = list(t.fields)
        code = self.code = Code(self.names)
        self.now = [code.field(i) for i in range(len(self.names))]
        self.sizes = [v.high - v.low + 1 for v in t.fields.values()]
        self.low = [v.low for v in t.fields.values()]
        if math.prod(self.sizes) >= 1 << 31:
            raise Unfit(f"{t.name} has too many possible states to number them")
        if len(t.starts() or ()) != 1:
            raise Unfit(f"{t.name} can start in more than one way")
        first = t.start()
        self.start = [getattr(first, k) for k in self.names]
        ends = every(lambda: t._advance(self._state()))
        self.won, self.lost = (_choose(ends, lambda p: int(p.result == end)) for end in (WIN, LOSE))
        ways = [p for p in ends if p.result == WIN]
        self.far = _of("min", nearest(ways, scaled=False), FAR) if ways else FAR
        self.moves = [self._move(m) for m in t.moves]

    def _state(self):
        s = object.__new__(self.task.State)
        for (k, kind), v in zip(self.task.fields.items(), self.now):
            setattr(s, k, kind.wrap(v, k))
        s._stage = self.task.stages[0]
        return s

    def _move(self, move):
        """(unmet needs, [quantity afterwards], every way through it). Afterwards also counts for a move that is refused: what it would do."""
        def run():
            s, kept = self._state(), []
            token = NEEDS.set(kept)
            try:
                cost = self.task.actions[move.name](s, **dict(move.args))
            finally:
                NEEDS.reset(token)
            if cost not in (None, 1):
                raise Unfit(f"{move} does not cost 1")
            return s, kept
        ways = every(run)
        if any(not isinstance(p.weight, int) for p in ways):
            raise Unfit(f"{move} uses chance")
        unmet = _choose(ways, lambda p: functools.reduce(lambda a, b: a + b, (1 - _known(c.truth if isinstance(c, Fact) else c) for c, _ in p.result[1]), 0))
        return unmet, [_choose(ways, lambda p: plain(getattr(p.result[0], k))) for k in self.names], ways

    def missing(self, move):
        """[whether a need of this move speaks of the quantity], [how much is missing of it]"""
        ways = self.moves[move][2]
        said = [[(_names(c.tree, set()), c.lack(scaled=False)) for c, _ in p.result[1] if isinstance(c, Fact)] for p in ways]
        lacks = [{k: [n for names, n in needs if k in names] for k in self.names} for needs in said]
        def pick(k, value): return _choose([p._replace(result=value(by[k])) for p, by in zip(ways, lacks)], lambda p: p.result)
        return [pick(k, lambda n: int(bool(n))) for k in self.names], [pick(k, lambda n: functools.reduce(lambda a, b: _of("max", a, b), n, 0)) for k in self.names]

    def before(self, x, move):
        """What x is after this move, said in the quantities before it"""
        return self.code.into(x, self.moves[move][1])

    def show(self):
        code, text = self.code, [f"won: {self.code.show(self.won)}"]
        for i, (m, (unmet, after, _)) in enumerate(zip(self.task.moves, self.moves)):
            change = ", ".join(f"{k} = {code.show(v)}" for k, v, v0 in zip(self.names, after, self.now) if not (isinstance(v, Sym) and v.i == v0.i))
            text.append(f"{m}\n    does: {change or 'nothing'}\n    unmet needs: {code.show(unmet)}\n    wins if: {code.show(self.before(self.won, i))}")
        return "\n".join(text)


# The machine

def _pack(codes, outs, width):
    """codes and the results wanted of each, as arrays with one size. Fields take the first `width` places."""
    outs = [[c.place(x) for x in out] for c, out in zip(codes, outs)]  # may add lines
    most = -(-max(len(c.lines) for c in codes) // 32) * 32  # few sizes, few compilations
    lines = np.zeros((len(codes), most, 3), np.int32)
    for p, c in enumerate(codes):
        n = len(c.fields)
        rows = np.array([(OPS.index(op), a, b) for op, a, b in c.lines], np.int32).reshape(-1, 3)
        real = rows[:, 0] > 0
        rows[:, 1:] += (width - n) * ((rows[:, 1:] >= n) & real[:, None])
        lines[p, :len(rows)] = rows
    where = np.array([[x + (width - len(c.fields)) * (x >= len(c.fields)) for x in out] for c, out in zip(codes, outs)], np.int32)
    return lines, where


@jax.jit
def _run(lines, where, fields):
    """lines [program, line, 3], where [program, result], fields [program, field, state] -> [program, result, state]"""
    def one(lines, where, fields):
        width, most = len(fields), len(lines)
        held = jnp.zeros((width + most, fields.shape[1]), jnp.int32).at[:width].set(fields)

        def go(held, line):
            at, (op, i, j) = line
            a, b = held[i], held[j]
            by = jnp.maximum(b, 1)
            all_ = a + b, a - b, a * b, a // by, a % by, jnp.minimum(a, b), jnp.maximum(a, b), (a >= b).astype(jnp.int32), (a == b).astype(jnp.int32)
            new = jnp.full_like(a, i)
            for k, x in enumerate(all_, 1):
                new = jnp.where(op == k, x, new)
            return held.at[at].set(new), None
        held, _ = jax.lax.scan(go, held, (jnp.arange(most) + width, lines))
        return held[where]
    return jax.vmap(one)(lines, where, fields)


BLOCK = 32  # states looked at in one go, per program


@functools.partial(jax.jit, static_argnames=("moves", "most"))
def _search(lines, where, sizes, low, start, less, moves, most):
    """Lists the states that can be reached, in the order in which they are found, and then works backwards.
    where: won, lost, then for every move its unmet needs and the quantities afterwards. less [program, move]: the moves for a second solution."""
    programs, fields = sizes.shape
    step = jnp.cumprod(jnp.concatenate([jnp.ones((programs, 1), jnp.int32), sizes[:, :-1]], 1), 1)
    rows, room = jnp.arange(programs)[:, None], most + 1

    def values(keys): return keys[:, None] // step[..., None] % sizes[..., None] + low[..., None]

    def grow(c):
        known, count, done, to, won, lost, left = c
        i = done[:, None] + jnp.arange(BLOCK)
        real = i < count[:, None]
        i = jnp.where(real, i, room)  # beyond the end: not written
        keys = jnp.where(real, known[rows, jnp.minimum(i, room - 1)], 0)
        got = _run(lines, where, values(keys))
        win, lose = got[:, 0] > 0, got[:, 1] > 0
        said = got[:, 2:].reshape(programs, moves, 1 + fields, BLOCK)
        after = said[:, :, 1:] - low[:, None, :, None]
        inside, ok = ((after >= 0) & (after < sizes[:, None, :, None])).all(2), (said[:, :, 0] == 0) & ~(win | lose)[:, None]
        new = jnp.where(ok & inside, (after * step[:, None, :, None]).sum(2), keys[:, None]).swapaxes(1, 2)  # [program, state, move]
        left = left | (real[:, None] & ok & ~inside).any((1, 2))
        flat = jnp.where(real[..., None], new, -1).reshape(programs, -1)
        fresh = (flat >= 0) & ~(flat[:, :, None] == known[:, None]).any(2)
        order = jnp.argsort(flat, 1, stable=True)  # of equal ones the first comes first
        line = jnp.take_along_axis(flat, order, 1)
        fresh &= jnp.zeros_like(fresh).at[rows, order].set(jnp.concatenate([jnp.ones((programs, 1), bool), line[:, 1:] != line[:, :-1]], 1))
        place = jnp.where(fresh, count[:, None] + jnp.cumsum(fresh, 1) - 1, room)
        known = known.at[rows, place].set(flat, mode="drop")
        found = count + fresh.sum(1)
        to, won, lost = to.at[rows, i].set(new, mode="drop"), won.at[rows, i].set(win, mode="drop"), lost.at[rows, i].set(lose, mode="drop")
        return known, jnp.minimum(found, room), jnp.where(found > most, room, jnp.minimum(done + BLOCK, count)), to, won, lost, left

    first = ((start - low) * step).sum(1)
    blank = jnp.zeros((programs, room), bool)
    known, count, _, to, won, lost, left = jax.lax.while_loop(lambda c: (c[2] < c[1]).any(), grow, (
        jnp.full((programs, room), -1).at[:, 0].set(first), jnp.ones(programs, jnp.int32), jnp.zeros(programs, jnp.int32), jnp.zeros((programs, room, moves), jnp.int32), blank, blank,
        jnp.zeros(programs, bool)))
    real = jnp.arange(room) < count[:, None]
    order = jnp.argsort(known, 1)
    line = jnp.take_along_axis(known, order, 1)
    at = jax.vmap(lambda line, order, to: order[jnp.minimum(jnp.searchsorted(line, to.reshape(-1), method="scan_unrolled"), room - 1)].reshape(to.shape))(line, order, to)
    at = jnp.where(real[..., None], at, jnp.arange(room)[:, None])

    def distance(use):
        """Moves to a win with the moves that may be used [program, move]"""
        def back(c):
            far, _ = c
            new = jnp.minimum(far, 1 + jnp.where(use[:, None] & ~(won | lost)[..., None], far[rows[..., None], at], 1 << 20).min(2))
            return new, (new != far).any()
        return jax.lax.while_loop(lambda c: c[1], back, (jnp.where(won & real, 0, 1 << 20), True))[0]
    far = distance(jnp.ones((programs, moves), bool))
    return dict(count=count, state=values(jnp.where(real, known, 0)).swapaxes(1, 2), far=far, next=at, won=won & real, without=distance(less)[:, 0], left=left)


class Solved(NamedTuple):
    """Arrays over [program, state, ...]. State 0 is the first one, the others follow in the order in which they are found."""
    rules: list
    kept: object      # which of the given programs these are
    count: object     # states of each program
    state: object     # [program, state, field]
    far: object       # moves to a win, inf if there is none
    next: object      # [program, state, move]: the state after it. A refused move stays
    won: object
    without: object   # moves to a win from the first state without the moves in `less`


def solve(programs, most=200, less=None, wanted=None, chunk=512):
    """Solves all programs that can reach at most `most` states. less[p]: moves of program p to do without, for `Solved.without`.
    wanted(far, without) -> which programs to keep, from the distance of the first state."""
    rules = [p if isinstance(p, Rules) else Rules(p) for p in programs]
    fields, moves = max(len(r.names) for r in rules), max(len(r.moves) for r in rules)
    kept = []
    for a in range(0, len(rules), chunk):
        part = rules[a:a + chunk]
        real = len(part)
        if len(rules) > chunk:
            part = part + part[:1] * (chunk - real)  # one shape, one compilation
        n = len(part)
        sizes, low, start = np.ones((n, fields), np.int32), np.zeros((n, fields), np.int32), np.zeros((n, fields), np.int32)
        use, outs = np.ones((n, moves), bool), []
        for p, r in enumerate(part):
            f = len(r.names)
            sizes[p, :f], low[p, :f], start[p, :f] = r.sizes, r.low, r.start
            rows = [r.won, r.lost]
            for unmet, after, _ in r.moves:
                rows += [unmet, *after, *[0] * (fields - f)]
            outs.append(rows + [1, *[0] * fields] * (moves - len(r.moves)))
            if less is not None and p < real:
                use[p, less[a + p]] = False
        found = {k: np.asarray(v) for k, v in _search(*_pack([r.code for r in part], outs, fields), sizes, low, start, use, moves, most).items()}
        good = (found["count"] <= most) & (np.arange(n) < real)
        if (found["left"] & good).any():
            raise ValueError(f"{part[int((found['left'] & good).argmax())].task.name} leaves the range it gave for a quantity")
        far, without = (np.where(found[k] > 1 << 19, np.inf, found[k]) for k in ("far", "without"))
        if wanted:
            good &= wanted(far[:, 0], without)
        i = np.flatnonzero(good)
        kept.append((i + a, found["count"][i], found["state"][i, :most], far[i, :most], found["next"][i, :most], found["won"][i, :most], without[i]))
    which, *parts = (np.concatenate(x) for x in zip(*kept))
    return Solved([rules[p] for p in which], which, *parts)


def _small(x): return np.clip(x, -2, 2)


def read(solved, chunk=512):
    """What reading.Reader says of every state: quantities [program, state, field, 6], options [program, state, move, 4], pairs [program, state, move, field, 5]"""
    out = []
    fields, count = solved.state.shape[2], solved.next.shape[2]
    for a in range(0, len(solved.rules), chunk):
        part, now = solved.rules[a:a + chunk], solved.state[a:a + chunk]
        outs = []
        for r in part:
            f, far = len(r.names), lambda values: r.code.into(r.far, values)
            blank = [0] * (fields - f)
            sides = [far([*r.now[:i], v + by, *r.now[i + 1:]]) for by in (1, -1) for i, v in enumerate(r.now)]
            rows = [r.far, *sides[:f], *blank, *sides[f:], *blank]
            for m, (unmet, after, _) in enumerate(r.moves):
                named, short = r.missing(m)
                rows += [unmet, far(after), *after, *blank, *named, *blank, *short, *blank]
            outs.append(rows + [0] * (2 + 3 * fields) * (count - len(r.moves)))
        got = np.asarray(_run(*_pack([r.code for r in part], outs, fields), now.swapaxes(1, 2).astype(np.int32))).swapaxes(1, 2).astype(float)
        here, up, down = got[..., :1], got[..., 1:1 + fields], got[..., 1 + fields:1 + 2 * fields]
        real = np.array([[i < len(r.names) for i in range(fields)] for r in part])[:, None]
        open_ = np.array([[i < len(r.moves) for i in range(count)] for r in part])[:, None]
        live = ((np.arange(now.shape[1]) < solved.count[a:a + chunk, None]) & ~solved.won[a:a + chunk])[..., None]
        moves = got[..., 1 + 2 * fields:].reshape(*got.shape[:2], count, 2 + 3 * fields)
        unmet, gain = moves[..., 0], moves[..., 1] - here
        after, named, short = (moves[..., 2 + i * fields:2 + (i + 1) * fields] for i in range(3))
        up, down = up - here, down - here
        q = np.stack([now / 4, now > 0, _small(up), _small(down), (up != 0) | (down != 0), np.log1p(np.maximum(now, 0))], -1)
        o = np.stack([unmet == 0, unmet, _small(gain / 2), gain < 0], -1)
        change = after - now[:, :, None]
        e = np.stack([_small(change / 2), change != 0, named, _small(short / 2), after / 4], -1)
        out.append((q * (real & live)[..., None], o * (open_ & live)[..., None], e * ((open_ & live)[..., None] & real[:, :, None])[..., None]))
    return tuple(np.concatenate(x) for x in zip(*out))
