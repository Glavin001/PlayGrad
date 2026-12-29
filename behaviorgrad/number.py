"""Numbers and comparisons that remember what a plain number forgets.

An author writes ordinary Python. The same code then runs on these numbers, and they keep
  - which way the result moves when an input moves, separately to each side,
  - by how much a comparison was missed, so that `x >= 9` still says "3 short" when it is false,
  - where every value came from, in words.
Each comparison that decides an `if` asks the active tape for its answer. A tape can follow the truth, or try both answers in turn.
Trying both is what turns a plain `if` into distances, into probabilities and into batched JAX (see `every`).
"""
from contextvars import ContextVar
from fractions import Fraction
import builtins
from collections import Counter
import functools
import math
import os
import sys
from typing import NamedTuple

TIE = 1e-9
QUESTIONS = 512  # in one way through a program
TAPE = ContextVar("behaviorgrad_tape", default=None)
NEEDS = ContextVar("behaviorgrad_needs", default=None)  # a list while a bg.check runs: all its conditions are kept, met or not
WORDS = {">=": "<", "<": ">=", "<=": ">", ">": "<=", "==": "!=", "!=": "=="}


def library(*values):
    """The array library of the values, or None for plain Python numbers."""
    return next((v.__array_namespace__() for v in values if hasattr(v, "__array_namespace__")), None)


def _refused(cls):
    for name, (sign, instead) in INSTEAD.items():
        for one in (name, "r" + name) if name != "invert" else (name,):
            setattr(cls, f"__{one}__", _refuse(sign, instead))


def lift(value, tree=None):
    if isinstance(value, Num):
        return value
    if isinstance(value, Fact):
        return where(value, 1, 0)
    if type(value).__module__ == "numpy" and not getattr(value, "ndim", 1):  # a NumPy scalar
        value = value.item()
    whole = isinstance(value, int)
    if library(value) is None:
        if not isinstance(value, (int, float, Fraction)):
            raise TypeError(f"{value!r} is not a number")
        return Num(int(value) if whole else value, 0, (value, value), whole, value if tree is None else tree)
    return Num(value, 0, None, False, tree or f"array{id(value)}")


def plain(value):
    """The bare value. Exact fractions stay fractions."""
    if isinstance(value, (Num, Pick)):
        return value.plain
    if isinstance(value, Fact):
        return value.truth
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(map(plain, value))
    return value


def author(f=None):
    """The frame of the author's code that is running. blocks.py holds programs too. f: start looking from this frame"""
    f, here = f or sys._getframe(1), os.path.dirname(os.path.abspath(__file__))
    while f and os.path.dirname(os.path.abspath(f.f_code.co_filename)) == here and os.path.basename(f.f_code.co_filename) != "blocks.py":
        f = f.f_back
    return f


def line():
    """Where in the author's code this happens, for messages: "workshop.py:12"."""
    f = author()
    return f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}" if f else "an unknown line"


def _span(f, *spans):
    """Range of a result from the ranges of its parts, by trying the corners. None if unknown."""
    if any(s is None for s in spans):
        return None
    try:
        corners = [()]
        for s in spans:
            corners = [c + (end,) for c in corners for end in s]
        found = [f(*c) for c in corners]
        return builtins.min(found), builtins.max(found)
    except (ArithmeticError, ValueError):
        return None


def show(tree, outer=0):
    if not isinstance(tree, tuple):
        return str(tree) if not isinstance(tree, (float, Fraction)) else f"{float(tree):g}"
    op, *parts = tree
    level = {"+": 1, "-": 1, "*": 2, "/": 2, "//": 2, "%": 2, "**": 3}.get(op, .5 if op in WORDS else None)
    if level is None:
        return f"{op}({', '.join(map(show, parts))})"
    if len(parts) == 1:
        return f"-{show(parts[0], 3)}"
    text = f"{show(parts[0], level)} {op} {show(parts[1], level + 1)}"
    return f"({text})" if level < outer else text


class Num:
    """value v, its rate of change d in the direction being tried, the declared range, whether it only takes whole values, and its formula."""
    __slots__ = "v", "d", "span", "whole", "tree"
    __hash__ = None
    __array_priority__ = 1000

    def __init__(self, v, d=0, span=None, whole=False, tree="?"):
        self.v, self.d, self.span, self.whole, self.tree = v, d, span, whole, tree

    plain = property(lambda self: self.v)
    text = property(lambda self: show(self.tree))

    def __repr__(self):
        return f"{self.v if library(self.v) is None else 'array'} ({self.text})"

    def __add__(self, o): return _add(self, o)
    def __radd__(self, o): return _add(o, self)
    def __sub__(self, o): return _sub(self, o)
    def __rsub__(self, o): return _sub(o, self)
    def __mul__(self, o): return _mul(self, o)
    def __rmul__(self, o): return _mul(o, self)
    def __truediv__(self, o): return _div(self, o)
    def __rtruediv__(self, o): return _div(o, self)
    def __floordiv__(self, o): return _floor(self, o)
    def __rfloordiv__(self, o): return _floor(o, self)
    def __mod__(self, o): return _mod(self, o)
    def __rmod__(self, o): return _mod(o, self)
    def __divmod__(self, o): return _floor(self, o), _mod(self, o)
    def __pow__(self, o): return _pow(self, o)
    def __and__(self, o): return _both(self, o)
    def __rand__(self, o): return _both(o, self)
    def __or__(self, o): return _either(self, o)
    def __ror__(self, o): return _either(o, self)
    def __xor__(self, o): return _odd(self, o)
    def __rxor__(self, o): return _odd(o, self)
    def __neg__(self): return Num(-self.v, -self.d, _span(lambda a: -a, self.span), self.whole, ("-", self.tree))
    def __pos__(self): return self
    def __abs__(self): return abs_(self)
    def __ge__(self, o): return compare(">=", self, o)
    def __gt__(self, o): return compare(">", self, o)
    def __le__(self, o): return compare("<=", self, o)
    def __lt__(self, o): return compare("<", self, o)
    def __eq__(self, o): return compare("==", self, o)
    def __ne__(self, o): return compare("!=", self, o)
    def __bool__(self):
        fact = self != 0
        fact.words = self.text
        return bool(fact)

    def __index__(self):
        """Used as a position in a list. Every value it can have becomes one way through the code, like an `if` per item."""
        tape = TAPE.get()
        moving = tape is not None and tape.whole and isinstance(self.v, int)
        if not self.whole and not moving:
            raise TypeError(f"{self.text} is not a whole number, so it cannot be a position ({line()})")
        if isinstance(tape, Script) and not tape.luck:
            if self.span is None or self.span[1] - self.span[0] >= tape.most:
                raise TypeError(f"{self.text} is used as a position, but its range is not known or too wide. Declare one, for example bg.Count(0, 9) ({line()})")
            low, high = self.span
            while low < high:
                middle = (low + high + 1) // 2
                low, high = (middle, high) if self >= middle else (low, middle - 1)
            return low
        if library(self.v) is not None:
            raise TypeError(f"{self.text} is a batch of numbers here. Run the program through bg.Batch")
        if moving:
            tape.stop(self.d, f"[{self.text}]")
        return int(self.v)

    def _bare(self, *_):
        raise TypeError(f"{self.text} would lose its history here. Use bg.sin, bg.sqrt, ... in place of math, or mark the function with @bg.opaque ({line()})")
    __float__ = __int__ = __round__ = __floor__ = __ceil__ = __trunc__ = _bare


def _record():
    """The record that hangs on the running tape, if every decision is written down"""
    tape = TAPE.get()
    return tape.record if tape is not None else None


def _math(op, span=None):
    """Turns a formula for (value, rate, whole) into an operation on anything number-like. span: the range of the result, if trying the corners is not enough."""
    def wrap(f):
        def run(a, b):
            if isinstance(b, (str, Pick)) or isinstance(a, (str, Pick)):
                return NotImplemented
            a, b = lift(a), lift(b)
            if op in ("//", "%") and (record := _record()) and not (_fixed(a) and _fixed(b)):
                times = record.fits(a, b, _steps(a, b))
                if op == "//":
                    return times
                left = a - times * b
                return Num(left.v, 0, _rest(a, b, left.span), left.whole, left.tree)
            v, d, whole = f(a, b)
            known = _span(lambda x, y: f(Num(x), Num(y))[0], a.span, b.span)
            return Num(v, d, span(a, b, known) if span and known else known, whole, (op, a.tree, b.tree))
        return run
    return wrap


# What Python can write between numbers, but this language has no meaning for. With what to write in its place
INSTEAD = {"lshift": ("<<", "a * 2 ** 3"), "rshift": (">>", "a // 2 ** 3"), "matmul": ("@", "sum(x * y for x, y in zip(a, b))"), "invert": ("~", "`not` for flags, or -1 - a")}


def _refuse(sign, instead):
    def run(self, *_):
        raise TypeError(f"`{sign}` is not one of the building blocks. Write {instead} ({line()}). All of them: docs/building-blocks.md")
    return run


def _ratio(a, b):
    exact = isinstance(a, (int, Fraction)) and isinstance(b, (int, Fraction))
    return Fraction(a) / b if exact else a / b


@_math("+")
def _add(a, b): return a.v + b.v, a.d + b.d, a.whole and b.whole
@_math("-")
def _sub(a, b): return a.v - b.v, a.d - b.d, a.whole and b.whole
@_math("*")
def _mul(a, b): return a.v * b.v, _times(a.d, b.v) + _times(b.d, a.v), a.whole and b.whole
@_math("/", lambda a, b, known: None if b.span[0] <= 0 <= b.span[1] else known)
def _div(a, b):
    v = _ratio(a.v, b.v)
    return v, 0 if _still(a.d) and _still(b.d) else _ratio(a.d - v * b.d, b.v), False
def _steps(a, b):
    v = a.v // b.v
    if library(v) is None and v * b.v == a.v:  # exactly on a step: the side decides
        v -= a.d * b.v - a.v * b.d < 0
    return v


def _stop(op, *parts, text=None):
    """Whole numbers can jump over the step of this operation, so it has no slope for them."""
    tape = TAPE.get()
    if tape is not None and tape.whole and any(not _still(p.d) for p in parts):
        tape.stop(1, show(text or (op, *(p.tree for p in parts))))


def _rest(a, b, known):
    """The range of a remainder."""
    (low, high), (least, most) = a.span, b.span
    if least <= 0:
        return None
    if least == most and low // most == high // most:
        return known
    return 0, builtins.min(most - (a.whole and b.whole), high) if low >= 0 else most - (a.whole and b.whole)


@_math("//", lambda a, b, known: None if b.span[0] <= 0 <= b.span[1] else known)
def _floor(a, b):
    _stop("//", a, b)
    return _steps(a, b), 0, a.whole and b.whole
@_math("%", _rest)
def _mod(a, b):
    _stop("%", a, b)
    v = _steps(a, b)
    return a.v - v * b.v, a.d - _times(b.d, v), a.whole and b.whole
@_math("**", lambda a, b, known: (0, known[1]) if a.span[0] < 0 < a.span[1] and b.span[0] == b.span[1] and b.v % 2 == 0 else known)
def _pow(a, b):
    if not _still(b.d):
        raise TypeError("only constant powers have a slope here")
    return a.v ** b.v, 0 if _still(a.d) else a.d * b.v * a.v ** (b.v - 1), a.whole and b.whole


def _still(d): return library(d) is None and d == 0
def _fixed(n): return not isinstance(n.tree, (str, tuple))  # a number that stands in the code
def _times(d, v): return 0 if _still(d) else d * v
def _side(d): return (d > 0) - (d < 0)


class Fact:
    """A comparison with its margin. `n` is left minus right. `words` is set where "off by" makes no sense: flags and options."""
    __slots__ = "op", "n", "d", "whole", "scale", "tree", "words"
    __hash__ = None

    def __init__(self, op, n, d, whole, scale, tree, words=None):
        self.op, self.n, self.d, self.whole, self.scale, self.tree, self.words = op, n, d, whole, scale, tree, words

    @property
    def truth(self):
        n = self.n
        if library(n) is None and not _still(self.d) and abs(n) <= TIE:
            n = _side(self.d)  # a tie, decided by where the inputs are heading
        return {">=": lambda: n >= 0, ">": lambda: n > 0, "<=": lambda: n <= 0, "<": lambda: n < 0, "==": lambda: n == 0, "!=": lambda: n != 0}[self.op]()

    def lack(self, answer=True, scaled=True):
        """How far the inputs are from giving this answer. 0 when they give it already."""
        op, n, one = self.op if answer else WORDS[self.op], self.n, int(self.whole)
        xp = library(n)
        if op == "==":
            far = abs(n)
        elif op == "!=":
            far = (n == 0) * one
        else:
            short = (-n if op[0] == ">" else n) + (one if op in "<>" else 0)
            far = xp.maximum(short, 0) if xp else builtins.max(short, 0)
        return far / self.scale if scaled and self.scale != 1 else far

    def __bool__(self):
        tape = TAPE.get()
        if tape is not None:
            return tape.ask(self)
        if library(self.n) is not None:
            raise TypeError(f"`{self}` has a different answer in every row of the batch. Run the program through bg.batch")
        return bool(self.truth)

    def say(self, answer=True):
        """The comparison in words, or its opposite."""
        op = self.op if answer else WORDS[self.op]
        if self.words and not isinstance(self.tree[2], str):  # a flag
            return self.words if answer else f"not {self.words}"
        return f"{show(self.tree[1])} {op} {show(self.tree[2])}"

    __repr__ = say

    def other(self):
        """The opposite question"""
        return Fact(WORDS[self.op], self.n, self.d, self.whole, self.scale, (WORDS[self.op],) + self.tree[1:], self.words and f"not {self.words}")

    # In Python, True is 1 and False is 0, so a comparison is also a number
    def __add__(self, o): return _add(self, o)
    def __radd__(self, o): return _add(o, self)
    def __sub__(self, o): return _sub(self, o)
    def __rsub__(self, o): return _sub(o, self)
    def __mul__(self, o): return _mul(self, o)
    def __rmul__(self, o): return _mul(o, self)
    def __truediv__(self, o): return _div(self, o)
    def __rtruediv__(self, o): return _div(o, self)
    def __floordiv__(self, o): return _floor(self, o)
    def __mod__(self, o): return _mod(self, o)
    def __neg__(self): return -lift(self)
    def __pos__(self): return lift(self)
    def __abs__(self): return lift(self)
    def __and__(self, o): return _both(self, o)
    def __rand__(self, o): return _both(o, self)
    def __or__(self, o): return _either(self, o)
    def __ror__(self, o): return _either(o, self)
    def __xor__(self, o): return _odd(self, o)
    def __rxor__(self, o): return _odd(o, self)
    def __ge__(self, o): return compare(">=", self, o)
    def __gt__(self, o): return compare(">", self, o)
    def __le__(self, o): return compare("<=", self, o)
    def __lt__(self, o): return compare("<", self, o)
    def __eq__(self, o): return compare("==", self, o)
    def __ne__(self, o): return compare("!=", self, o)
    def __int__(self): return int(bool(self))
    __index__ = __int__
    def __float__(self): return float(bool(self))


for _kind in Num, Fact:
    _refused(_kind)


class Pair(Fact):
    """Whether two comparisons have the same answer. Each keeps its own margin, so this still knows how far it is from turning over."""
    __slots__ = "a", "b"

    def __init__(self, op, a, b):
        self.a, self.b = a, b
        super().__init__(op, lift(a).v - lift(b).v, 0, True, 1, (op, a.tree, b.tree))

    def lack(self, answer=True, scaled=True):
        a, b = self.a, self.b
        alike = (self.op == "==") == answer
        ways = [_most(a.lack(x, scaled), b.lack(x == alike, scaled)) for x in (True, False)]
        return -_most(-ways[0], -ways[1])

    def say(self, answer=True): return f"({self.a.say()}) {self.op if answer else WORDS[self.op]} ({self.b.say()})"
    __repr__ = say
    def other(self): return Pair(WORDS[self.op], self.a, self.b)


def _yes(x):
    """A yes or no as a comparison, or None if x is something else."""
    if isinstance(x, Fact):
        return x
    if isinstance(x, Num) and x.span and 0 <= x.span[0] and x.span[1] <= 1 and (x.whole or isinstance(x.v, int)):
        fact = compare("!=", x, 0)
        fact.words = x.text
        return fact


def _logic(name):
    """& | ^ between yes and no. Between other numbers they work on bits, which nothing here can follow."""
    def wrap(f):
        def run(a, b):
            parts = [_yes(lift(x)) if isinstance(x, (bool, int)) else _yes(x) for x in (a, b)]
            if any(p is None for p in parts):
                raise TypeError(f"`{name}` only works between comparisons and flags here ({line()})")
            return f(*parts)
        return run
    return wrap


@_logic("&")
def _both(a, b): return _mul(a, b)
@_logic("|")
def _either(a, b): return _sub(_add(a, b), _mul(a, b))
@_logic("^")
def _odd(a, b): return Pair("!=", a, b)


def compare(op, a, b, picks=None):
    if isinstance(b, (str, Pick, type(None))):
        return NotImplemented
    if op in ("==", "!=") and (isinstance(a, Fact) or isinstance(b, Fact)):
        if isinstance(a, bool) or isinstance(b, bool):
            fact, answer = (b, a) if isinstance(a, bool) else (a, b)
            return fact if answer == (op == "==") else fact.other()
        if (one := _yes(a)) is not None and (two := _yes(b)) is not None:
            return Pair(op, one, two)
    a, b = lift(a), lift(b)
    n = _sub(a, b)
    tape = TAPE.get()
    if tape is not None and tape.strict and picks is None:
        _stop(op, n, text=(op, a.tree, b.tree))
    whole = a.whole and b.whole
    wide = 1 if whole or n.span is None else n.span[1] - n.span[0]
    return Fact(op, n.v, n.d, whole, float(wide) if 0 < wide < math.inf else 1, (op, a.tree, b.tree))


class Pick:
    """One of a few named options, held as its position."""
    __slots__ = "v", "options", "tree"
    __hash__ = None

    def __init__(self, v, options, tree="?"):
        self.v, self.options, self.tree = v, options, tree

    plain = property(lambda self: self.v if library(self.v) is not None else self.options[self.v])

    def _same(self, op, o):
        if isinstance(o, Pick):
            other, name = o.v, o.tree
        elif o in self.options:
            other, name = self.options.index(o), repr(o)
        else:
            raise ValueError(f"{o!r} is not one of {self.options}")
        return Fact(op, (self.v != other) * 1, 0, True, 1, (op, self.tree, name), f"{show(self.tree)} {op} {name}")

    def __eq__(self, o): return self._same("==", o)
    def __ne__(self, o): return self._same("!=", o)
    def __repr__(self): return f"{self.plain} ({self.tree})"


# Tapes

class Refused(Exception):
    """An action whose needs are not met."""


class Tape:
    """Follows the truth and writes down what decided the result."""
    record = None  # a Record while every decision is written down
    whole = strict = False  # while a slope along a whole number is asked for. strict: a comparison ends it too, not only a remainder or a position

    def __init__(self, rng=None):
        self.asked, self.steps, self.limits, self.blind, self.rng, self.weight, self.stops = [], [], [], False, rng, 1, []

    def stop(self, d, text):
        """The slope along a whole number ends here."""
        if not _still(d):
            self.stops.append(f"{text} in {line()}")

    def ask(self, fact):
        if library(fact.n) is not None:
            raise TypeError(f"`{fact}` has a different answer in every row of the batch. Run the program through bg.batch")
        answer = bool(fact.truth)
        self.asked.append((fact, answer))
        if self.record:
            self.record.ask(fact, answer)
        return answer

    def chance(self, p):
        if self.rng is None:
            raise RuntimeError("bg.chance needs a source of random numbers. Pass rng=random.Random(seed)")
        return self.rng.random() < p

    def __enter__(self):
        self._token = TAPE.set(self)
        return self

    def __exit__(self, *_):
        TAPE.reset(self._token)


class Same:
    """Gives equal formulas the same key. A part that occurs in many places is looked at once. Hashing the formula itself would walk through it every time, and a loop of 20 rounds with an `if` can hold a part a million times."""
    def __init__(self):
        self.ids, self.codes, self.kept = {}, {}, []

    def __call__(self, tree):
        todo = [tree]
        while todo:
            t = todo[-1]
            if not isinstance(t, tuple) or id(t) in self.ids:
                todo.pop()
            elif parts := [c for c in t if isinstance(c, tuple) and id(c) not in self.ids]:
                todo += parts
            else:
                code = tuple(self.ids[id(c)] if isinstance(c, tuple) else c for c in t)
                self.ids[id(t)] = ("part", self.codes.setdefault(code, len(self.codes)))
                self.kept.append(t)  # an id is only good as long as its tuple is there
                todo.pop()
        return self.ids[id(tree)] if isinstance(tree, tuple) else tree


class Script(Tape):
    """Gives the listed answers, then yes to everything new. `luck` limits this to dice, so that comparisons keep their true answer.
    With `dice`, a function from a position to a random number, a chance becomes one more comparison."""
    def __init__(self, answers, luck, dice, most=512):
        super().__init__()
        self.answers, self.luck, self.dice, self.known, self.thrown, self.most = list(answers), luck, dice, {}, 0, most
        self.place, self.same, self.lines = 0, Same(), None

    def next(self):
        if self.place == len(self.answers):
            if self.place >= QUESTIONS:
                raise RuntimeError(f"{line()} is still asking after {QUESTIONS} questions. If this is a loop, give it an end that does not depend on the state, for example `while x < 9 and n < 20`")
            self.answers.append(True)
        self.place += 1
        if self.lines is not None:
            self.lines[line()] += 1
        return self.answers[self.place - 1]

    def ask(self, fact):
        if self.luck:
            return super().ask(fact)
        question = self.same(fact.tree)
        if question not in self.known:  # the same question gets the same answer
            opposite = self.same((WORDS[fact.op],) + fact.tree[1:])
            self.known[question] = not self.known[opposite] if opposite in self.known else self.next()
            self.asked.append((fact, self.known[question]))
            if self.record:
                self.record.ask(fact, self.known[question])
        return self.known[question]

    def chance(self, p):
        value = plain(p)
        if library(value) is None and value in (0, 1):
            return bool(value)
        if self.dice:
            self.thrown += 1
            throw = Num(self.dice(self.thrown), tree=f"dice {self.thrown}")
            return bool(throw < p)
        answer = self.next()
        self.weight = self.weight * (value if answer else 1 - value)
        return answer


class Path(NamedTuple):
    result: object
    asked: list
    weight: object
    refused: bool


def every(run, luck=False, dice=None, most=512, record=None):
    """Run a function once for every combination of answers it can ask for. This is how a plain `if` becomes data.
    record: makes a new Record for every way."""
    todo, paths, runs, wrong, lines = [()], [], 0, None, Counter()
    while todo:
        script = todo.pop()
        runs += 1
        if runs > most:
            asked = "".join(f"On one of them the inputs decide {lines.total()} questions, {times} of them in {where}. " for where, times in lines.most_common(1))
            raise RuntimeError(f"more than {most} ways through this code. {asked}Shorten its loops, or use bg.where, bg.min and bg.max, which do not branch")
        with Script(script, luck, dice, most) as tape:
            if runs == most:  # only this once, because it takes time
                tape.lines = lines
            tape.record = record and record()
            try:
                paths.append(Path(run(), tape.asked, tape.weight, False))
            except Refused:
                paths.append(Path(None, tape.asked, tape.weight, True))
            except (ArithmeticError, IndexError) as e:
                if luck:
                    raise  # with true answers this is the author's error. Otherwise it is a way the inputs never take
                wrong = e
        todo += [tuple(tape.answers[:i]) + (False,) for i in range(len(script), len(tape.answers))]
    if wrong and not paths:
        raise wrong
    return paths


def lack(path, scaled=True):
    """Distance from the inputs to this way through the code: the worst of its unmet comparisons."""
    return functools.reduce(lambda a, b: _most(a, b), (f.lack(answer, scaled) for f, answer in path.asked), 0)


def closest(paths):
    """The way that needs the least. Between equals, the one with the fewest answers to change. The way that is really taken needs nothing."""
    def needs(p): return lack(p), sum(bool(f.truth) != answer for f, answer in p.asked), sum(f.lack(answer) for f, answer in p.asked), len(p.asked)
    return min(paths, key=needs, default=None)


def nearest(paths, scaled=True):
    """Distance to the closest of several ways."""
    return functools.reduce(lambda a, b: -_most(-a, -b), (lack(p, scaled) for p in paths), math.inf)


def _most(a, b):
    xp = library(a, b)
    return xp.maximum(a, b) if xp else builtins.max(a, b)


# Functions an author can use

def need(condition, why=None):
    """In an action: it is allowed only if this holds. Put needs before changes. In a bg.check: a right answer has to meet this."""
    kept = NEEDS.get()
    if kept is not None:
        kept.append((condition, why))
        return
    if not condition:
        raise Refused(why)


def chance(p):
    """True with probability p. A solver looks at both outcomes, a batch draws one."""
    tape = TAPE.get()
    if tape is None:
        raise RuntimeError("bg.chance only works while a program is running")
    return tape.chance(p)


def step(**values):
    """Name intermediate results, so that they can be taught as steps."""
    tape = TAPE.get()
    if tape is not None:
        for k, v in values.items() if tape.record else ():
            if isinstance(v, Num) and isinstance(v.tree, str) and v.tree in tape.record.cells:
                tape.record.cells[v.tree].label = k
        tape.steps += [(k, plain(v)) for k, v in values.items()]


def _extreme(sign, word):
    def pick(*values, **named):
        """Extreme value. Named arguments also tell which one decided, and by how much. So do the keys of a dict or a bg.table."""
        places = None
        if len(values) == 1 and not named and hasattr(values[0], "items"):
            named = dict(values[0].items())
            places = [k if isinstance(k, tuple) else (k,) for k in named]
            places = places if all(isinstance(i, int) for k in places for i in k) else None
        elif len(values) + len(named) == 1 and values and not isinstance(values[0], (Num, Fact, int, float, Fraction)):
            return pick(*values[0])
        else:
            named = {**{str(i): v for i, v in enumerate(values)}, **named}
        items = {k: lift(v) for k, v in named.items()}
        xp = library(*(n.v for n in items.values()))
        best = None
        for k, n in items.items():
            if best is None:
                best, name = n, k
            elif xp:
                best = Num((xp.maximum if sign > 0 else xp.minimum)(best.v, n.v), 0, None, best.whole and n.whole)
            elif compare(">", _mul(n, sign), _mul(best, sign), picks=True).truth:
                best, name = n, k
        tape = TAPE.get()
        if tape is not None and not xp:
            rest = [abs(best.v - n.v) for k, n in items.items() if k != name]
            tape.limits.append((name, builtins.min(rest, default=None)))
        ends = [n.span for n in items.values()]
        both = builtins.max if sign > 0 else builtins.min
        span = None if None in ends else (both(e[0] for e in ends), both(e[1] for e in ends))
        if not any(isinstance(v, (Num, Fact)) or library(v) for v in named.values()):
            return best.v
        if record := _record():
            never = (-sign * math.inf,) * 2  # an option that can never be picked, such as a place outside of a table
            options = [(place, n) for place, n in zip(places or [(i,) for i in range(len(items))], items.values()) if n.span != never]
            if not options:
                return -sign * math.inf
            return record.step(word, options, Num(best.v, 0, span, all(n.whole for _, n in options)))
        return Num(best.v, best.d, span, all(n.whole for n in items.values()), (word,) + tuple(n.tree for n in items.values()))
    return pick


max_, min_ = _extreme(1, "max"), _extreme(-1, "min")


def abs_(x):
    if not isinstance(x, Num):
        return abs(x)
    up = library(x.v) is None and (x.v > 0 or x.v == 0 and x.d >= 0)
    span = x.span and (0 if x.span[0] <= 0 <= x.span[1] else builtins.min(map(abs, x.span)), builtins.max(map(abs, x.span)))
    if record := _record():
        return record.step("abs", [((0,), x), ((1,), -x)], Num(abs(x.v), 0, span, x.whole))
    return Num(abs(x.v), x.d if up else -x.d, span, x.whole, ("abs", x.tree))


def where(condition, yes, no):
    """`yes if condition else no` for numbers, without branching."""
    truth = condition.truth if isinstance(condition, Fact) else condition
    yes, no = lift(yes), lift(no)
    xp = library(truth)
    span = yes.span and no.span and (builtins.min(yes.span[0], no.span[0]), builtins.max(yes.span[1], no.span[1]))
    if isinstance(condition, Fact) and (record := _record()):
        return record.where(condition, yes, no, Num(xp.where(truth, yes.v, no.v) if xp else (yes if truth else no).v, 0, span, yes.whole and no.whole))
    if not xp:
        n = yes if truth else no
        return Num(n.v, n.d, span, yes.whole and no.whole, ("where", condition.tree, yes.tree, no.tree)) if isinstance(condition, Fact) else n
    return Num(xp.where(truth, yes.v, no.v), 0, span, yes.whole and no.whole, ("where", condition.tree if isinstance(condition, Fact) else f"array{id(truth)}", yes.tree, no.tree))


def _curve(name, slope, span=lambda f, s: _span(f, s)):
    f = getattr(math, name)

    def run(x):
        if not isinstance(x, Num):
            xp = library(x)
            return getattr(xp, name)(x) if xp else f(x)
        xp = library(x.v)
        v = getattr(xp, name)(x.v) if xp else f(x.v)
        return Num(v, 0 if _still(x.d) else x.d * slope(x.v, v), span(f, x.span), False, (name, x.tree))
    return run


sqrt = _curve("sqrt", lambda x, y: math.inf if y == 0 else .5 / y)
exp = _curve("exp", lambda x, y: y)
log = _curve("log", lambda x, y: 1 / x)
sin = _curve("sin", lambda x, y: math.cos(x), lambda f, s: (-1, 1))
cos = _curve("cos", lambda x, y: -math.sin(x), lambda f, s: (-1, 1))
tanh = _curve("tanh", lambda x, y: 1 - y * y)


def opaque(f):
    """Code that cannot be looked into, such as a physics engine. It gets bare numbers. Only what-ifs can tell what it does."""
    @functools.wraps(f)
    def call(*args, **named):
        tape = TAPE.get()
        if tape is not None:
            tape.blind = True
        return f(*map(plain, args), **{k: plain(v) for k, v in named.items()})
    return call
