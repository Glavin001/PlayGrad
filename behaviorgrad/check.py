"""Say what makes an answer right, and nothing about how to find it.

    @bg.check
    def detour(rock: ..., *, path: ...):     # the question, then after the * the answer
        bg.need(length <= 2.6)               # every condition a right answer has to meet

There can be any number of right answers. The conditions are the judge, so a right answer that nobody thought of is as good as a known one.
"""
import math
from typing import NamedTuple

from .number import NEEDS, Fact, Tape, plain
from .program import rule
from .rivals import _wrap


class Short(NamedTuple):
    what: str       # the condition that is not met
    by: object      # how much is missing. None where a distance makes no sense

    def __str__(self): return self.what + (f", {float(self.by):.3g} short" if self.by is not None else "")


def check(f):
    """What makes an answer right. Arguments before the * are the question, arguments after it the answer. State each condition with bg.need."""
    rule(f)
    f.question, f.answer = f.seen, f.hidden
    if not f.answer:
        raise TypeError(f"{f.__name__}: put the answer after a *, for example def {f.__name__}({', '.join(f.question[:-1]) or 'question'}, *, {f.question[-1]})")
    return f


def conditions(f, values):
    kept, inputs = [], _wrap(f, values)
    token = NEEDS.set(kept)
    try:
        f(**inputs)
    finally:
        NEEDS.reset(token)
    return kept


def missing(f, **values):
    """The conditions that an answer does not meet, and by how much. Nothing is missing from a right answer, however it was found."""
    with Tape():
        kept = conditions(f, values)
        return [Short(why or (c.say() if isinstance(c, Fact) else "a condition"), plain(c.lack(scaled=False)) if isinstance(c, Fact) else None)
                for c, why in kept if not (c.truth if isinstance(c, Fact) else c)]


def distance(f, values):
    """How far an answer is from being right: 0 exactly when every condition is met, so a right answer is never pushed anywhere."""
    return sum(c.lack() if isinstance(c, Fact) else 0. if c else 1. for c, _ in conditions(f, values)) + 0.


def spread(kinds, names):
    """(name, place in its row or None, kind) for every single number"""
    out = []
    for k in names:
        kind = kinds[k]
        out += [(k, i, kind.kind) for i in range(kind.n)] if hasattr(kind, "n") else [(k, None, kind)]
    return out


def flat(f, answer):
    """An answer as a plain list of numbers. A single value may be given without its name."""
    answer = answer if isinstance(answer, dict) else {f.answer[0]: answer}
    out = [float(plain(answer[k] if i is None else answer[k][i])) for k, i, _ in spread(f.kinds, f.answer)]
    if not all(map(math.isfinite, out)):
        raise ValueError(f"{f.__name__}: {answer} is not a usable answer")
    return out


def named(f, numbers):
    out = {}
    for (k, i, _), v in zip(spread(f.kinds, f.answer), numbers):
        if i is None:
            out[k] = v
        else:
            out.setdefault(k, []).append(v)
    return out
