"""What a student can read from any program, in the same form for all of them.

A program is a set of quantities and a set of options. For every moment the language can say, without help from the author,
    of each quantity    how much there is, and how the goal comes closer if it grows or shrinks by one
    of each option      whether it is allowed, how many needs are unmet, and how far the goal is after it
    of each pair        what the option does to the quantity, also when it is not allowed yet, and what it still needs of it
None of this says which option is good. Names and their order are left out, so nothing can be learnt by heart from them.
"""
import math

from .number import NEEDS, Fact, Tape, every, nearest, plain
from .program import LOSE, WIN, Count, task

QUANTITY, OPTION, PAIR = 6, 4, 5  # how many numbers are said of each


def _names(tree, found):
    if isinstance(tree, str):
        found.add(tree)
    elif isinstance(tree, tuple):
        for part in tree[1:]:
            _names(part, found)
    return found


def _small(x): return max(-2., min(2., x))


class Reader:
    """reader(state) -> (quantities, options, pairs) as nested lists of numbers. For programs whose fields are whole quantities."""
    def __init__(self, program):
        t = self.task = task(program)
        if odd := [k for k, v in t.fields.items() if not isinstance(v, Count)]:
            raise TypeError(f"{odd[0]} is not a bg.Count or bg.Flag")
        self.names, self.known = list(t.fields), {}

    def far(self, values, stage="play"):
        """Distance to the goal in its own units: 0 is won"""
        key = (stage, *values)
        if key not in self.known:
            s = object.__new__(self.task.State)
            for (k, kind), v in zip(self.task.fields.items(), values):
                setattr(s, k, kind.wrap(v, k))
            s._stage = stage
            left = self.task.hops.get(stage, math.inf)
            to = [p for p in every(lambda: self.task._advance(s.copy())) if self.task.hops.get(p.result, math.inf) < left or p.result == WIN]
            self.known[key] = min(float(plain(nearest(to, scaled=False))), 99.)
        return self.known[key]

    def __call__(self, state):
        t, now = self.task, [getattr(state, k) for k in self.names]
        if state.stage in (WIN, LOSE):
            raise ValueError("this game is over")
        stage, here = state.stage, self.far(now, state.stage)
        quantities = []
        for i, v in enumerate(now):
            up, down = (self.far([*now[:i], v + by, *now[i + 1:]], stage) - here for by in (1, -1))
            quantities.append([v / 4, float(v > 0), _small(up), _small(down), float(up != 0 or down != 0), math.log1p(v)])
        options, pairs = [], []
        for m in t.moves:
            s, kept = t.wrap(state).copy(), []
            token = NEEDS.set(kept)
            try:
                with Tape():
                    t.actions[m.name](s, **dict(m.args))
                    unmet = {}
                    for c, _ in kept:
                        if isinstance(c, Fact):
                            short = float(plain(c.lack(scaled=False)))
                            for k in _names(c.tree, set()):
                                unmet[k] = max(unmet.get(k, 0.), short)
                    refused = sum(not (c.truth if isinstance(c, Fact) else c) for c, _ in kept)
            finally:
                NEEDS.reset(token)
            after = [int(plain(getattr(s, k))) for k in self.names]
            gain = self.far(after, stage) - here
            options.append([float(not refused), float(refused), _small(gain / 2), float(gain < 0)])
            pairs.append([[_small((b - a) / 2), float(b != a), float(k in unmet), _small(unmet.get(k, 0.) / 2), b / 4] for k, a, b in zip(self.names, now, after)])
        return quantities, options, pairs
