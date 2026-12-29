"""What a rule can teach: its steps, its slopes, and which wrong rules a set of examples cannot tell from the right one."""
from fractions import Fraction
import math
import random
from typing import NamedTuple

from .number import Num, Pick, Tape, plain
from .program import Flag, Many

CLOSE = 1e-8


class Trace(NamedTuple):
    value: object
    steps: list      # (name, value) from bg.step
    limits: list     # for each named bg.max and bg.min: which one decided, and its lead over the next
    branches: list   # (comparison, answer, distance to the other answer)
    formula: str
    blind: bool      # part of it ran in opaque code


class Slope(NamedTuple):
    """How the result moves with one input. left and right differ at a kink. jump: the result itself is different just beside this point.
    none: a whole number or a flag runs into something it can only jump over, such as `%`. source then says where."""
    kind: str        # smooth, kink, jump, none
    left: object
    right: object
    source: str = "exact"


class Seen(NamedTuple):
    """One observation of a rule: inputs, the result, and any slopes that were shown with it."""
    inputs: dict
    value: object
    slopes: dict = {}


def _wrap(f, inputs, along=None, side=0):
    named, moved = {}, along is None
    for k, kind in f.kinds.items():
        if k not in inputs:
            raise TypeError(f"{f.__name__} needs {k}")
        row = isinstance(kind, Many) and (kind if kind.over else Many(kind.kind, len(inputs[k])))  # a rule takes a row of any length
        n = row.wrap(row.flat(inputs[k]), k) if row else kind.wrap(inputs[k], k)
        for name, one in ((k + row.name(i), m) for i, m in enumerate(n)) if row else ((k, n),):
            if isinstance(one, Num) and isinstance(one.v, int) and not one.whole:
                one.v = Fraction(one.v)
            if name == along:
                if not isinstance(one, Num):
                    raise TypeError(f"{k} is a choice. It has rivals, not a slope")
                one.d, one.whole, moved = side, False, True
        named[k] = inputs[k] if isinstance(n, Pick) and k in f.hidden else n
    if not moved:
        raise TypeError(f"{f.__name__} has no input {along!r}")
    return named


def trace(f, **inputs):
    """Run a rule and keep how it got there."""
    with Tape() as tape:
        out = f(**_wrap(f, inputs))
        value = plain(out)
    return Trace(value, tape.steps, tape.limits, [(repr(c), a, c.lack(not a, scaled=False)) for c, a in tape.asked], getattr(out, "text", str(out)), tape.blind)


def _beside(f, inputs, along, side):
    kind = f.kinds[along.partition("[")[0]] if along.partition("[")[0] in f.kinds else None
    kind = kind.kind if isinstance(kind, Many) else kind
    with Tape() as tape:
        tape.whole, tape.strict = getattr(kind, "whole", False), isinstance(kind, Flag)
        out = f(**_wrap(f, inputs, along, side))
        return plain(out), side * out.d if isinstance(out, Num) else 0, tape.blind, tape.stops


def slope(f, along, **inputs):
    """The slope of a rule along one input, or one item of a row such as "change[2]", separately to each side."""
    here = plain(f(**_wrap(f, inputs)))
    left, right = _beside(f, inputs, along, -1), _beside(f, inputs, along, 1)
    if left[2] or right[2]:  # something opaque in the way: measure it from outside
        if "[" in along:
            raise TypeError("the slope along one item of a row cannot be measured through opaque code")
        h = 1e-4 * max(1., abs(float(inputs[along])))
        near = [float(plain(f(**inputs | {along: inputs[along] + s * h}))) for s in (-1, 1)]
        return Slope("smooth", (float(here) - near[0]) / h, (near[1] - float(here)) / h, "estimated")
    if stops := left[3] or right[3]:
        return Slope("none", None, None, stops[0])
    if not (_same(left[0], here) and _same(right[0], here)):
        return Slope("jump", None, None)
    return Slope("smooth" if _same(left[1], right[1]) else "kink", left[1], right[1])


def _same(a, b):
    if isinstance(a, (int, float, Fraction)) and isinstance(b, (int, float, Fraction)):
        return a == b or abs(a - b) <= CLOSE * max(1, abs(a), abs(b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


def settings(f):
    """Every combination of the hidden choices."""
    found = [{}]
    for k in f.hidden:
        values = f.kinds[k].values()
        if values is None:
            raise TypeError(f"{k} has too many values to list as rival rules")
        found = [s | {k: v} for s in found for v in values]
    return found


def see(f, truth, slopes=(), **inputs):
    """What an example shows when the hidden choices are `truth`."""
    return Seen(inputs, plain(f(**_wrap(f, inputs | truth))), {k: slope(f, k, **inputs, **truth) for k in slopes})


def fits(f, setting, seen):
    """Would this rule have shown the same? An example without a slope at a kink says nothing about slopes there."""
    if not _same(plain(f(**_wrap(f, seen.inputs | setting))), seen.value):
        return False
    return all(s.kind == t.kind and _same(s.left, t.left) and _same(s.right, t.right)
               for k, s in seen.slopes.items() for t in [slope(f, k, **seen.inputs, **setting)])


def rivals(f, examples, among=None):
    """The settings of the hidden choices that fit every example. More than one left means that the examples do not teach the rule."""
    return [s for s in (settings(f) if among is None else among) if all(fits(f, s, e) for e in examples)]


class Question(NamedTuple):
    inputs: dict
    bits: float     # expected information about which rule is right
    left: float     # rivals expected to remain


def question(f, among, pool=None, cost=lambda inputs: 1, slopes=(), rng=None, tries=200):
    """The inputs whose answer separates the most rivals for its cost. Drawn from the declared ranges if no pool is given."""
    rng = rng or random.Random(0)
    pool = pool or [{k: f.kinds[k].draw(rng) for k in f.seen} for _ in range(tries)]
    best = None
    for inputs in pool:
        groups = []
        for s in among:
            shown = see(f, s, slopes, **inputs)
            for g in groups:
                if fits(f, s, g[0]):
                    g[1] += 1
                    break
            else:
                groups.append([shown, 1])
        n = len(among)
        q = Question(inputs, sum(-c / n * math.log2(c / n) for _, c in groups), sum(c * c for _, c in groups) / n)
        if best is None or q.bits / cost(inputs) > best.bits / cost(best.inputs) + 1e-12:
            best = q
    return best
