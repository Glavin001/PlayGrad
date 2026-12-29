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
import functools
import math
from typing import NamedTuple

TIE = 1e-9
TAPE = ContextVar("behaviorgrad_tape", default=None)
NEEDS = ContextVar("behaviorgrad_needs", default=None)  # a list while a bg.check runs: all its conditions are kept, met or not
WORDS = {">=": "<", "<": ">=", "<=": ">", ">": "<=", "==": "!=", "!=": "=="}


def library(*values):
    """The array library of the values, or None for plain Python numbers."""
    return next((v.__array_namespace__() for v in values if hasattr(v, "__array_namespace__")), None)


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
    level = {"+": 1, "-": 1, "*": 2, "/": 2, "//": 2, "%": 2, "**": 3}.get(op)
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
        if library(self.v) is not None:
            raise TypeError(f"{self.text} is a batch of numbers here and cannot pick a list item. Use an `if` per item, or an action argument")
        if not self.whole:
            raise TypeError(f"{self.text} is not a whole number")
        return int(self.v)

    def _bare(self, *_):
        raise TypeError(f"{self.text} would lose its history here. Use bg.sin, bg.sqrt, ... in place of math, or mark the function with @bg.opaque")
    __float__ = __int__ = __round__ = __floor__ = __ceil__ = __trunc__ = _bare


def _math(op):
    """Turns a formula for (value, rate, whole) into an operation on anything number-like."""
    def wrap(f):
        def run(a, b):
            if isinstance(b, (str, Pick)) or isinstance(a, (str, Pick)):
                return NotImplemented
            a, b = lift(a), lift(b)
            v, d, whole = f(a, b)
            return Num(v, d, _span(lambda x, y: f(Num(x), Num(y))[0], a.span, b.span), whole, (op, a.tree, b.tree))
        return run
    return wrap


def _ratio(a, b):
    exact = isinstance(a, (int, Fraction)) and isinstance(b, (int, Fraction))
    return Fraction(a) / b if exact else a / b


@_math("+")
def _add(a, b): return a.v + b.v, a.d + b.d, a.whole and b.whole
@_math("-")
def _sub(a, b): return a.v - b.v, a.d - b.d, a.whole and b.whole
@_math("*")
def _mul(a, b): return a.v * b.v, _times(a.d, b.v) + _times(b.d, a.v), a.whole and b.whole
@_math("/")
def _div(a, b):
    v = _ratio(a.v, b.v)
    return v, 0 if _still(a.d) and _still(b.d) else _ratio(a.d - v * b.d, b.v), False
@_math("//")
def _floor(a, b):
    v = a.v // b.v
    if library(v) is None and v * b.v == a.v:  # exactly on a step: the side decides
        v -= a.d * b.v - a.v * b.d < 0
    return v, 0, a.whole and b.whole
@_math("%")
def _mod(a, b):
    v = _floor(a, b).v
    return a.v - v * b.v, a.d - _times(b.d, v), a.whole and b.whole
@_math("**")
def _pow(a, b):
    if not _still(b.d):
        raise TypeError("only constant powers have a slope here")
    return a.v ** b.v, 0 if _still(a.d) else a.d * b.v * a.v ** (b.v - 1), a.whole and b.whole


def _still(d): return library(d) is None and d == 0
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


def compare(op, a, b):
    if isinstance(b, (str, Pick, type(None))):
        return NotImplemented
    a, b = lift(a), lift(b)
    n = _sub(a, b)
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
    def __init__(self, rng=None):
        self.asked, self.steps, self.limits, self.blind, self.rng, self.weight = [], [], [], False, rng, 1

    def ask(self, fact):
        if library(fact.n) is not None:
            raise TypeError(f"`{fact}` has a different answer in every row of the batch. Run the program through bg.batch")
        answer = bool(fact.truth)
        self.asked.append((fact, answer))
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


class Script(Tape):
    """Gives the listed answers, then yes to everything new. `luck` limits this to dice, so that comparisons keep their true answer.
    With `dice`, a function from a position to a random number, a chance becomes one more comparison."""
    def __init__(self, answers, luck, dice):
        super().__init__()
        self.answers, self.luck, self.dice, self.known, self.thrown = list(answers), luck, dice, {}, 0
        self.place = 0

    def next(self):
        if self.place == len(self.answers):
            self.answers.append(True)
        self.place += 1
        return self.answers[self.place - 1]

    def ask(self, fact):
        if self.luck:
            return super().ask(fact)
        if fact.tree not in self.known:  # the same question gets the same answer
            opposite = (WORDS[fact.op],) + fact.tree[1:]
            self.known[fact.tree] = not self.known[opposite] if opposite in self.known else self.next()
            self.asked.append((fact, self.known[fact.tree]))
        return self.known[fact.tree]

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


def every(run, luck=False, dice=None, most=512):
    """Run a function once for every combination of answers it can ask for. This is how a plain `if` becomes data."""
    todo, paths, runs = [()], [], 0
    while todo:
        script = todo.pop()
        runs += 1
        if runs > most:
            raise RuntimeError(f"more than {most} ways through this code. Shorten its loops, or use bg.where, bg.min and bg.max, which do not branch")
        with Script(script, luck, dice) as tape:
            try:
                paths.append(Path(run(), tape.asked, tape.weight, False))
            except Refused:
                paths.append(Path(None, tape.asked, tape.weight, True))
            except ArithmeticError:
                if luck:
                    raise  # with true answers this is the author's error. Otherwise it is a way the inputs never take
        todo += [tuple(tape.answers[:i]) + (False,) for i in range(len(script), len(tape.answers))]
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
        tape.steps += [(k, plain(v)) for k, v in values.items()]


def _extreme(sign, word):
    def pick(*values, **named):
        """Extreme value. Named arguments also tell which one decided, and by how much."""
        named = {**{str(i): v for i, v in enumerate(values)}, **named}
        if len(named) == 1 and not isinstance(*named.values(), (Num, int, float, Fraction)):
            return pick(*values[0])
        items = {k: lift(v) for k, v in named.items()}
        xp = library(*(n.v for n in items.values()))
        best = None
        for k, n in items.items():
            if best is None:
                best, name = n, k
            elif xp:
                best = Num((xp.maximum if sign > 0 else xp.minimum)(best.v, n.v), 0, None, best.whole and n.whole)
            elif compare(">", _mul(n, sign), _mul(best, sign)).truth:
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
        return Num(best.v, best.d, span, best.whole, (word,) + tuple(n.tree for n in items.values()))
    return pick


max_, min_ = _extreme(1, "max"), _extreme(-1, "min")


def abs_(x):
    if not isinstance(x, Num):
        return abs(x)
    up = library(x.v) is None and (x.v > 0 or x.v == 0 and x.d >= 0)
    span = x.span and (0 if x.span[0] <= 0 <= x.span[1] else builtins.min(map(abs, x.span)), builtins.max(map(abs, x.span)))
    return Num(abs(x.v), x.d if up else -x.d, span, x.whole, ("abs", x.tree))


def where(condition, yes, no):
    """`yes if condition else no` for numbers, without branching."""
    truth = condition.truth if isinstance(condition, Fact) else condition
    yes, no = lift(yes), lift(no)
    xp = library(truth)
    if not xp:
        n = yes if truth else no
        return Num(n.v, n.d, n.span, n.whole, ("where", condition.tree, yes.tree, no.tree)) if isinstance(condition, Fact) else n
    span = yes.span and no.span and (builtins.min(yes.span[0], no.span[0]), builtins.max(yes.span[1], no.span[1]))
    return Num(xp.where(truth, yes.v, no.v), 0, span, yes.whole and no.whole, ("where", condition.tree if isinstance(condition, Fact) else "?", yes.tree, no.tree))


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
