"""Ordinary Python, followed while it runs.

An author writes names, lists, `if`, loops and functions. A student that works in steps needs to know where every number is kept, and one step for every decision.
Both stand in the source already. So the source of a rule is read once, and a second copy is made that does the same and also says what it does:

    low = min(low, level)       the newest value of `low` has one place in memory, which is written over. So has every number in a list or a dict
    if level < low:             both sides run, and every name or place that they change is picked with one bg.where
        low = level
    for i in range(j):          every step knows the whole numbers of its line, here i and j

The copy is only used to compile a rule and to record its steps. What is right is decided by the author's own code in plain Python: Rule.agree compares the two.
Functions that it calls are copied too, wherever they stand, except those of libraries. Follower.left says which could not be, and why.
An `if` whose sides cannot become one, for example because one of them ends a loop, stays two ways through the code. Follower.apart says which, and why.
A rule that cannot be copied at all runs as it is. Follower.why says why.
"""
import __future__
import ast
import builtins
import collections
import copy
import functools
import inspect
import linecache
import math
import operator
import os
import sysconfig
import types

import jax.numpy as jnp

from .number import TAPE, Fact, Num, Refused, _fixed, author, compare, lift, line, max_, min_, plain, where
from .record import NoSteps, Table, names, site

CHANGES = {"append", "extend", "insert", "remove", "pop", "popitem", "clear", "sort", "reverse", "update", "setdefault", "add", "discard", "write", "send", "step", "need", "print"}  # calls that leave something behind
WORTH = ast.If, ast.IfExp, ast.BoolOp, ast.For, ast.While, ast.comprehension  # a function without any of these, or min and max, is one formula. It can run as it is
LIBRARIES = tuple(os.path.realpath(d) + os.sep for d in {os.path.dirname(__file__), *(sysconfig.get_path(k) for k in ("stdlib", "platstdlib", "purelib", "platlib"))})
PROGRAMS = os.path.join(os.path.realpath(os.path.dirname(__file__)), "programs") + os.sep
PLAIN = ast.Assign, ast.AugAssign, ast.AnnAssign, ast.If, ast.For, ast.While, ast.Pass, ast.Expr, ast.Break, ast.Continue
UNREAD = ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom, ast.Await, ast.AsyncFor, ast.AsyncFunctionDef, ast.AsyncWith, ast.ClassDef, ast.With, ast.Try, ast.Match, ast.NamedExpr


class CannotMerge(Exception):
    """The two sides of an `if` cannot become one step. args: its number in the source, and why"""


class Again(Exception):
    """Something new is known about the rule. Follow it once more from the start"""


class CannotFollow(Exception):
    """The copy would not do the same as the author's code."""


class _Unset:
    def __repr__(self): return "a name without a value"


UNSET = _Unset()


def _record():
    tape = TAPE.get()
    return tape.record if tape is not None else None


def _moves(v): return isinstance(v, Fact) or isinstance(v, Num) and not _fixed(v)   # does it depend on the inputs?
def _number(v): return isinstance(v, (int, float, Num, Fact))
def _bare(v): return lift(int(v) if isinstance(v, bool) else v)
OUT = "__out"  # what a function returns, until it does
TOGETHER = "Let both sides write the same names and the same places of a list, and leave a loop or the function together"


def _endless(v): return isinstance(v, float) and math.isinf(v) or isinstance(v, Num) and v.span in ((math.inf,) * 2, (-math.inf,) * 2)


def _sure(fact):
    """Everything is smaller than math.inf, so this comparison needs no step. None: it has to be decided"""
    if len(fact.tree) == 3:
        for side, sign in (1, -1), (2, 1):
            if isinstance(end := fact.tree[side], float) and math.isinf(end):
                return fact.op == "!=" or fact.op[0] == ("<" if (end > 0) == (sign > 0) else ">")
    return None


def _infinite(text):
    return NoSteps(f"{line()}: {text} is infinite for some inputs. Write a number there that is larger than every result, such as 999")


class Follower:
    """What the copy of one rule tells while it runs. The copy calls it `__w`."""
    def __init__(self, f):
        self.f, self.copy, self.why = f, None, None
        self.own = set()    # names that ever hold something calculated from the inputs. Only these get a place in memory
        self.apart = {}     # number of an `if` -> why its sides are two ways through the code
        self.lines = {}     # number of an `if` -> its line
        self.fixed = {}     # the same for those where the source already says so
        self.codes = {}     # text that is used as a place -> a whole number
        self.count = 0      # how many `if`s, loops and so on the copy has
        self.helpers = {}   # a function outside the rule -> its copy, or itself if it is one formula
        self.left = {}      # name of such a function that cannot be followed -> why
        self.twice = set()  # functions that are called several times with the same whole numbers, as in clip(x) + clip(y)
        self.reset()
        try:
            _copy(self, f)
        except (CannotFollow, OSError, SyntaxError, StopIteration) as e:
            self.why = str(e) or "its source cannot be read"

    def reset(self):
        self.loops = []          # one entry for every loop that is running: [round, {name: whole number}]
        self.seen = {}           # whole numbers inside [ ] in this line
        self.frames = []         # the callers of the function that is running
        self.calls = collections.Counter()   # how often every function was called with the same whole numbers. For those in `twice`: from the same line, in the same round
        self.via = ""            # the lines that called the running function, if it is one of `twice`
        self.base = ()           # the whole numbers it was called with
        self.inside = 0          # how many `if`s are running both sides
        self.changed, self.at = [], None   # places of lists changed on this side, and the number of this `if`
        self.made = set()        # places of the steps since the first of these `if`s began

    def run(self, named):
        """The rule with these inputs, in one way through the code"""
        self.reset()
        if self.why:
            return self.f(**named)
        try:
            return self.copy(**named)
        except (CannotMerge, CannotFollow, Again, Refused, NoSteps):
            raise
        except Exception as e:
            if self.at is None:
                if isinstance(e, ValueError) and "not in list" in str(e):
                    raise IndexError(str(e)) from e  # xs.index(min(xs)), if every xs[i] == min(xs) is answered with no. No input takes this way
                raise
            raise CannotMerge(self.at, f"a side that is not taken fails with {type(e).__name__}") from e  # xs[i - 1] behind `if x > 0`

    def settled(self, call):
        """Call until nothing new turns up: a name that turns out to need a place, or an `if` whose sides have to stay apart"""
        while True:
            known = len(self.own), len(self.apart), len(self.twice), self.why
            try:
                out = call()
            except CannotMerge as e:
                number, why = e.args
                if number is None or number in self.apart:
                    self.why = why
                else:
                    self.apart[number] = why
                continue
            except Again:
                continue
            except CannotFollow as e:
                self.why = str(e)
                continue
            except RuntimeError as e:
                if self.ways() and str(e).startswith("more than"):
                    raise RuntimeError(f"{e if self.why else str(e).split('. ')[0]}{self.because()}") from None
                raise
            if known == (len(self.own), len(self.apart), len(self.twice), self.why):
                return out

    def ways(self):
        """Why there are several ways through the code, one sentence for every `if`"""
        return [f"the sides of the `if` in {self.lines[k]} cannot become one step: {why}" for k, why in self.apart.items()] + [f"the names of {k} cannot be followed: {why}" for k, why in self.left.items()] + [f"the names of {self.f.__name__} cannot be followed: {self.why}"] * bool(self.why)

    def because(self):
        """The same as the end of a message, with what helps"""
        said = self.ways()[-1:] if self.why else self.ways()[:3]
        return "".join(f". {x[0].upper()}{x[1:]}" for x in said) + (f". {TOGETHER}" if self.apart and not self.why else "")

    # where a step is

    def _code(self, v): return int(v) if isinstance(v, int) else self.codes.setdefault(v, -1 - len(self.codes))

    def place(self):
        """The whole numbers that the running line works with: the round of every loop, and what stands inside [ ]"""
        out = {}
        for _, numbers in self.loops:
            out |= numbers
        return tuple((out | self.seen).values())

    def start(self): self.seen = {}

    def index(self, text, value, bound):
        """A name inside [ ]. bound: it belongs to a comprehension and not to the whole line"""
        if isinstance(value, (int, str)) and not isinstance(value, bool):
            (self.loops[-1][1] if bound and self.loops else self.seen)[text] = self._code(value)
        return value

    def _tells(self, item, name, out):
        """The whole numbers in what a loop hands out. A number from memory tells its place there."""
        if isinstance(name, str):
            record = _record()
            if isinstance(item, Num) and isinstance(item.tree, str) and record and item.tree in record.cells:
                out.update({f"{name}.{i}": x for i, x in enumerate(record.cells[item.tree].index)})
            elif isinstance(item, (int, str)) and not isinstance(item, bool):
                out[name] = self._code(item)
        elif isinstance(item, (tuple, list)):
            for one, n in zip(item, name):
                self._tells(one, n, out)
        return out

    def enter(self):
        self.loops.append([-1, {}])
        return len(self.loops) - 1

    def turn(self, depth, name, item):
        """The next round of a loop"""
        now = self.loops[depth][0] + 1
        self.loops[depth:] = [[now, self._tells(item, name, {}) or {f"#{depth}": now}]]

    def leave(self, depth): del self.loops[depth:]

    def each(self, items, name):
        """for ... in items, in a comprehension"""
        depth = len(self.loops)
        self.loops.append([0, {}])
        for now, item in enumerate(items):
            self.loops[depth:] = [[now, self._tells(item, name, {}) or {f"#{depth}": now}]]
            yield item
        del self.loops[depth:]

    # names

    def name(self, text, value): return self.names((text,), (value,))[0]

    def names(self, texts, values):
        """texts = values. All values are calculated before the first is written, as in a, b = b, a"""
        out, pending = list(values), []
        if len(texts) != len(out):
            raise ValueError(f"{len(texts)} names for {len(out)} values")
        for i, (text, value) in enumerate(zip(texts, out)):
            self._hold(text, self.base, value, functools.partial(operator.setitem, out, i), pending, top=True)
        self._settle(pending)
        return tuple(out)

    def _hold(self, name, index, value, put, pending, top=False):
        """A number gets the place name[index], a list one for every number in it. put: hands back what the program goes on with."""
        if type(value) in ROWS:
            if top and isinstance(value, _Places) and (not value.top or (value.key, value.base) == (name, index)):
                return  # row = grid[i] is another name for the same list
            row = ROWS[type(value)](value)
            row.follower, row.key, row.base, row.top, row.group = self, name, index, top, [row]
            if isinstance(value, _Places):  # row = new: two names for one list. It moves to places of its own, because `new` will be written over
                row.group = value.group
                row.group.append(row)
            if isinstance(value, dict):
                row.default_factory = getattr(value, "default_factory", None)
            put(row)
            for k, v in list(row.raw_items()):
                self._hold(name, (*index, *row.at(k)), v, functools.partial(row.raw, k), pending)
        elif type(value) is tuple and any(map(_number, value)):
            parts = list(value)
            for i, v in enumerate(parts):
                self._hold(name, (*index, i), v, functools.partial(operator.setitem, parts, i), pending)
            pending.append((None, None, parts, put))
        elif _number(value) and _record() and not self.inside:
            if _endless(value):  # math.inf needs no place. bg.min leaves it out, and every comparison with it is decided
                return put(value if isinstance(value, float) else value.span[0])
            if _moves(value) and not (isinstance(value, Num) and isinstance(value.tree, str) and value.tree in _record().inputs):
                self.own.add(name)
            if name in self.own:
                pending.append((name, index, value, put))

    def _settle(self, pending, spot=None):
        """Calculate everything first, then write it to memory. spot: the place in the author's code that does it, if not the running line"""
        record, ready = _record(), []
        for name, index, value, put in pending:
            if name is None:
                ready.append((name, index, value, put, None))
                continue
            back, (file, number, exact) = lambda cell: cell, spot or site()
            if isinstance(value, bool) or isinstance(value, Fact) and value.tree[0] == "!=" and value.tree[2] == 0 and value.tree[1] in record.cells:  # an answer that is 1 or 0 already
                value = Num(value.n, 0, (0, 1), True, value.tree[1]) if isinstance(value, Fact) else value
                def back(cell): return Fact("!=", cell.v, 0, True, 1, ("!=", cell.tree, 0))
            elif isinstance(value, Fact):  # flag = x > 3 is kept as x - 3
                value, op, whole = record.margin(value)
                def back(cell, op=op, whole=whole): return Fact(op, cell.v, 0, whole, 1, (op, cell.tree, 0))
            value = _bare(value)
            cell = record.cells.get(value.tree) if isinstance(value.tree, str) else None
            fresh = cell and not cell.home and not any(isinstance(v, Num) and v.tree == value.tree for _, _, v, _, _ in ready)
            if not fresh and any(n in record.cells for n in names(value.tree)):
                value = record.step("formula", [((), value)], value, spot=(file, number, f"{exact}.{name}"))
            ready.append((name, index, value, put, back))
        for name, index, value, put, back in ready:
            put(tuple(value) if name is None else back(record.write(name + " name", index, value)))

    def add(self, a, b):
        """a += b"""
        if type(a) in ROWS:
            if self.inside and not isinstance(a, _Places):
                raise CannotMerge(self.at, "it changes a list that cannot be followed")
            a.extend(b)
            return a
        return a + b

    def write(self, to, k, v):
        """to[k] = v"""
        if self.inside and isinstance(to, Table):
            k = to.place(k)
            self.changed.append((to, k, to.raw_get(k)))
            to.raw(k, v)
        elif self.inside and not isinstance(to, _Places):
            raise CannotMerge(self.at, f"it changes a {type(to).__name__} that cannot be followed")
        else:
            to[k] = v

    def append(self, to, v):
        if self.inside and not isinstance(to, _Places):
            raise CannotMerge(self.at, f"it changes a {type(to).__name__} that cannot be followed")
        to.append(v)

    # if

    def fact(self, v):
        """A number as an answer: is it other than 0?"""
        v = compare("!=", v, 0) if isinstance(v, Num) and not _fixed(v) else v
        return v if not isinstance(v, Fact) or (sure := _sure(v)) is None else sure

    def ask(self, v):
        """An answer that decides which way the code goes on"""
        v = self.fact(v)
        if isinstance(v, Fact) and self.inside:
            raise CannotMerge(self.at, "there is a loop or another `if` in it that ends early, depending on the inputs")
        return bool(v)

    def both(self):
        """Both sides of an `if` run now"""
        if not self.inside:
            self.made = set()
        self.inside += 1

    def split(self, number, test): return Split(self, number, test)

    def fork(self, number, test):
        """An `if` whose sides cannot become one. The source says so already."""
        test = self.fact(test)
        if isinstance(test, Fact):
            self.apart.setdefault(number, self.fixed[number])
        return self.ask(test)

    def choose(self, number, test, yes, no):
        """yes if test else no"""
        test = self.fact(test)
        if not isinstance(test, Fact) or number in self.apart:
            return yes() if self.ask(test) else no()
        held, self.at = self.at, number
        self.both()
        a, b = yes(), no()
        self.inside -= 1
        if not (_number(a) and _number(b)):
            raise CannotMerge(number, "its sides are not numbers")
        self.at = held
        if _record() and (_endless(a) or _endless(b)):
            raise _infinite("a value")
        return where(test, a, b)

    def logic(self, number, word, decides, *parts):
        """a and b, a or b. decides: only the answer is needed, and not the number a or b"""
        together, held = None, self.at
        for part in parts:
            v = part()
            if number in self.apart:
                if part is parts[-1] or self.ask(v) == (word == "or"):
                    break
                continue
            if not decides and not isinstance(v, (Fact, bool)) and (together is not None or _moves(v)):
                raise CannotMerge(number, f"`{word}` hands on a number")
            v = self.fact(v)
            if isinstance(v, Fact):
                together = v if together is None else together & v if word == "and" else together | v
                self.at = number  # Python would not have looked at the next part for every input
            elif bool(v) == (word == "or"):
                self.at = held
                return v
        self.at = held
        return v if together is None else self.fact(together)  # still an answer, and not the number 0 or 1

    def other(self, v):
        """not v"""
        v = self.fact(v)
        return v.other() if isinstance(v, Fact) else not v

    # min and max

    def _extreme(self, sign, values, named):
        python, ours = (builtins.max, max_) if sign > 0 else (builtins.min, min_)
        if "key" in named or not values:
            return python(*values, **named)
        if len(values) == 1:
            depth, made, items = len(self.loops), isinstance(values[0], types.GeneratorType), []
            for i, v in enumerate(values[0].values() if isinstance(values[0], Table) else values[0]):
                items.append((tuple(x for _, numbers in self.loops[depth:] for x in numbers.values()) if made else (i,), v))
        else:
            items = [((i,), v) for i, v in enumerate(values)]
        if not any(_moves(v) for _, v in items):
            return python((v for _, v in items), **named)
        options = dict(items)
        if len(options) == len(items) and all(options) and len(set(map(len, options))) == 1:
            return ours(options)
        return ours(*[v for _, v in items])

    def min(self, *values, **named): return self._extreme(-1, values, named)
    def max(self, *values, **named): return self._extreme(1, values, named)

    # functions inside the rule

    def called(self, name, texts, values):
        """A function begins. Its names have a place for every whole number it is called with: first(3) is not first(4). Numbers that it is called with are written there first.
        If it is called again with the same whole numbers, as in clip(x) + clip(y), it counts as if its code stood at the line that calls it: with a place for every round of the loops there."""
        record = _record()
        if self.inside and len(self.frames) > 100:
            raise CannotMerge(self.at, "a function in it calls itself, and only the inputs decide when that ends")
        numbers = self._tells(tuple(values), texts, {})
        outer = any(name == f[0] for f in self.frames)
        frame, given = author(author().f_back), list(values)
        self.frames.append((name, self.loops, self.seen, self.base, self.via, record and record.waiting))
        if name in self.twice and not outer:  # what it calls itself with is known already
            self.via += f"+{frame.f_lineno}.{frame.f_lasti}"
            around = dict(enumerate(self.place()))
            n = self.calls[name, self.via, tuple(around.values())]
            self.calls[name, self.via, tuple(around.values())] += 1
            numbers = {**around, "nth": n, **numbers}
        elif record and name not in self.twice:
            if (name, tuple(numbers.values())) in self.calls:
                self.twice.add(name)
                raise Again
            self.calls[name, tuple(numbers.values())] += 1
        self.base, pending = tuple(numbers.values()), []
        for i, (text, value) in enumerate(zip(texts, values)):
            if _number(value) and _moves(value):
                self._hold(f"{name}.{text}", self.base, value, functools.partial(operator.setitem, given, i), pending)
        self._settle(pending, (frame.f_code.co_filename, frame.f_lineno, frame.f_lasti))
        self.loops, self.seen = [[0, numbers]], {}
        if record:
            record.waiting = []
        return tuple(given)

    def back(self, value):
        """It returns value"""
        name = self.frames[-1][0]
        if _number(value) or type(value) is tuple:
            value = self.name(f"{name}(){' ' * bool(self.via)}{self.via}", value)
        _, self.loops, self.seen, self.base, self.via, waiting = self.frames.pop()
        if record := _record():
            record.waiting = waiting
        return value


class Split:
    """One `if` while it runs. For an answer that depends on the inputs both sides run, one after the other, from the same start."""
    def __init__(self, follower, number, test):
        w, self.number = follower, number
        self.follower, self.test = w, w.fact(test)
        self.both = isinstance(self.test, Fact) and number not in w.apart
        self.after, self.places = {}, {}
        if self.both and (record := _record()):
            n, op, whole = record.margin(self.test)
            self.by = n.tree, op, whole

    def __iter__(self):
        w = self.follower
        if not self.both:
            self.side = w.ask(self.test)
            yield self.side
            return
        held = w.changed, w.at
        for self.side in (True, False):
            w.changed, w.at = [], self.number
            w.both()
            yield self.side
            w.inside -= 1
        w.changed, w.at = held

    def begin(self, texts, now):
        """What the names hold before the `if`"""
        if not hasattr(self, "before"):
            self.before = {n: now.get(n, UNSET) for n in texts}
        return tuple(self.before[n] for n in texts)

    def end(self, texts, now):
        """What they hold after this side. What it did to lists is undone, so that the other side finds them as they were."""
        self.after[self.side] = {n: now.get(n, UNSET) for n in texts}
        if self.both:
            changed = self.follower.changed
            self.places[self.side] = {(id(row), k): (row, k, row.raw_get(k)) for row, k, _ in changed}
            for row, k, old in reversed(changed):
                row.raw(k, old)

    def _left(self, row, side):
        """A list as this side left it. After the side ran, everything it changed was undone."""
        if not isinstance(row, Row):
            return row
        out = list(list.__iter__(row))
        for (i, k), (_, _, v) in self.places[side].items():
            if i == id(row):
                out[k:k + 1] = [v]
        return out

    def _pick(self, yes, no, text):
        """The value after the `if`"""
        if yes is no or no is UNSET:
            return yes
        if yes is UNSET:
            return no
        yes, no = self._left(yes, True), self._left(no, False)
        if type(yes) in ROWS and type(no) in ROWS or type(yes) is type(no) is tuple:
            if isinstance(yes, dict) or isinstance(no, dict) or len(yes) != len(no):
                raise CannotMerge(self.number, f"{text} is one list on one side and another on the other side")
            return type(yes)(self._pick(a, b, text) for a, b in zip(yes, no)) if type(yes) is tuple else [self._pick(a, b, text) for a, b in zip(yes, no)]
        if not (_number(yes) and _number(no)):
            raise CannotMerge(self.number, f"{text} is not a number on both sides")
        if not _moves(yes) and not _moves(no) and plain(yes) == plain(no):
            return yes
        a, b, record = _bare(yes), _bare(no), _record()
        span = a.span and b.span and (builtins.min(a.span[0], b.span[0]), builtins.max(a.span[1], b.span[1]))
        out = Num(jnp.where(self.test.truth, a.v, b.v), 0, span, a.whole and b.whole, ("where", self.test.tree, a.tree, b.tree))
        answer = (lambda n: compare("!=", n, 0)) if isinstance(yes, (bool, Fact)) and isinstance(no, (bool, Fact)) else lambda n: n
        if not record:
            return answer(out)
        file, number, exact = site()
        if _endless(yes) or _endless(no):
            raise _infinite(text)
        return answer(record.step("where", [((0,), a), ((1,), b)], out, self.by, spot=(file, number, f"{exact}.{text}")))

    def merge(self, texts, live, prefix):
        """The names after the `if`. live: those that are read later. The others are dropped."""
        w = self.follower
        if not self.both:
            return tuple(self.after[self.side][n] for n in texts)
        yes, no = self.after[True], self.after[False]
        out = [self._pick(yes[n], no[n], "what it returns" if n == OUT else n) if n in live else UNSET for n in texts]
        a, b = self.places[True], self.places[False]
        for one, two in (a, b), (b, a):
            for key, (row, k, _) in one.items():
                if key not in two and row.raw_get(k) is UNSET and getattr(row, "default_factory", None):  # n[k] += 1 on one side only
                    two[key], row.maybe = (row, k, row.default_factory()), self.number
        new = [[(id(row), k) for row, k, _ in side.values() if row.raw_get(k) is UNSET and not getattr(row, "maybe", None)] for side in (a, b)]
        if new[0] != new[1]:
            raise CannotMerge(self.number, "a list or dict gets longer on one side only, or in another order")
        picked = []
        for key, (row, k, _) in {**a, **b}.items():
            old = row.raw_get(k)
            picked.append((row, k, self._pick(a.get(key, (0, 0, old))[2], b.get(key, (0, 0, old))[2], getattr(row, "key", "a list"))))
        pending = []
        for row, k, v in picked:
            if not isinstance(row, Table):
                row.keep(k, v, pending)
        for i, (n, v) in enumerate(zip(texts, out)):
            if v is not UNSET and v is not self.before[n] and n != OUT:  # that gets its place when the function ends
                w._hold(prefix + n, w.base, v, functools.partial(operator.setitem, out, i), pending, top=True)
        if not w.inside:
            w._settle(pending)
        for row, k, v in picked:
            if isinstance(row, Table):
                w.write(row, k, v)
        return tuple(out)


# Lists and dicts whose numbers have places

class _Places:
    follower, key, base, top, stale, default_factory = None, "a list", (), True, False, None

    def _look(self):
        if self.stale:
            raise CannotFollow(f"{self.key} is one list with two names, and it is changed under the other name")

    def keep(self, k, v, pending):
        """self[k] = v"""
        w = self.follower
        self._look()
        for other in self.group:
            other.stale = other is not self
        self.group = [self]
        if w.inside:
            w.changed.append((self, k, self.raw_get(k)))
        self.raw(k, v)
        w._hold(self.key, (*self.base, *self.at(k)), v, functools.partial(self.raw, k), pending)

    def put(self, k, v):
        pending = []
        self.keep(k, v, pending)
        self.follower._settle(pending)

    def _alone(self):
        """For changes that cannot be undone for the other side of an `if`"""
        self._look()
        if self.follower.inside:
            raise CannotMerge(self.follower.at, f"{self.key} gets shorter or changes its order in it")
        for other in self.group:
            other.stale = other is not self
        self.group = [self]

    def __getitem__(self, k):
        self._look()
        return super().__getitem__(k)

    def __iter__(self):
        self._look()
        return super().__iter__()

    def __len__(self):
        self._look()
        return super().__len__()


class Row(_Places, list):
    def at(self, k): return k,
    def raw_get(self, k): return list.__getitem__(self, k) if k < list.__len__(self) else UNSET
    def raw_items(self): return enumerate(list.__iter__(self))

    def raw(self, k, v):
        if v is UNSET:
            list.pop(self)
        elif k == list.__len__(self):
            list.append(self, v)
        else:
            list.__setitem__(self, k, v)

    def _become(self, change, *a, **named):
        """Any other change: work out the new list, then write every number that has moved"""
        self._alone()
        new, pending, out = list(self), [], []
        out.append(getattr(new, change)(*a, **named))
        self.follower._hold(f"{self.key} taken", self.base, out[0], functools.partial(operator.setitem, out, 0), pending)
        for k in range(len(new), len(self)):
            list.pop(self)
        for k, v in enumerate(new):
            if self.raw_get(k) is not v:
                self.keep(k, v, pending)
        self.follower._settle(pending)
        return out[0]

    def __setitem__(self, k, v):
        if isinstance(k, slice):
            return self._become("__setitem__", k, v)
        k = operator.index(k)
        if not -len(self) <= k < len(self):
            raise IndexError("list assignment index out of range")
        self.put(k % len(self), v)

    def append(self, v): self.put(len(self), v)

    def extend(self, values):
        for v in list(values):
            self.append(v)

    def __iadd__(self, values):
        self.extend(values)
        return self

    def __delitem__(self, k): self._become("__delitem__", k)
    def insert(self, k, v): self._become("insert", k, v)
    def pop(self, k=-1): return self._become("pop", k)
    def remove(self, v): self._become("remove", v)
    def clear(self): self._become("clear")
    def reverse(self): self._become("reverse")
    def sort(self, **named): self._become("sort", **named)
    def copy(self): return list(self)


class Book(_Places, dict):
    maybe = None  # the number of an `if` after which one of the keys is only there for some inputs

    def _whole(self):
        self._look()
        if self.maybe:
            raise CannotMerge(self.maybe, f"{self.key} has a key on one side only, and all its keys are asked for later")

    def __iter__(self):
        self._whole()
        return dict.__iter__(self)

    def __len__(self):
        self._whole()
        return dict.__len__(self)

    def at(self, k): return tuple(map(self.follower._code, k if isinstance(k, tuple) else (k,)))
    def raw_get(self, k): return dict.get(self, k, UNSET)
    def raw_items(self): return dict.items(self)
    def raw(self, k, v): dict.pop(self, k) if v is UNSET else dict.__setitem__(self, k, v)

    def __setitem__(self, k, v): self.put(k, v)

    def __missing__(self, k):
        if self.default_factory is None:
            raise KeyError(k)
        self[k] = self.default_factory()
        return self[k]

    def update(self, *a, **named):
        for k, v in dict(*a, **named).items():
            self[k] = v

    def __ior__(self, other):
        self.update(other)
        return self

    def setdefault(self, k, v=None):
        if k not in self:
            self[k] = v
        return self[k]

    def __delitem__(self, k):
        self._alone()
        dict.__delitem__(self, k)

    def pop(self, k, *other):
        self._alone()
        return dict.pop(self, k, *other)

    def popitem(self):
        self._alone()
        return dict.popitem(self)

    def clear(self):
        self._alone()
        dict.clear(self)

    def copy(self): return dict(self)


def _looks(cls, base, look, *methods):
    for m in methods:
        setattr(cls, m, lambda self, *a, m=m: (look(self), getattr(base, m)(self, *a))[1])


_looks(Row, list, _Places._look, "__add__", "__mul__", "__rmul__", "__contains__", "__reversed__", "__eq__", "index", "count")
_looks(Book, dict, Book._whole, "__contains__", "__eq__", "get", "items", "keys", "values")
ROWS = {list: Row, Row: Row, dict: Book, Book: Book, collections.defaultdict: Book}


# Reading and writing the source

def _code(text, at, **parts):
    """Statements given as text. The names in parts are replaced by pieces of the author's code. at: the statement whose line they count to"""
    class Fill(ast.NodeTransformer):
        def visit_Name(self, node): return parts.get(node.id, node)

        def visit_Expr(self, node):
            if isinstance(node.value, ast.Name) and isinstance(parts.get(node.value.id), list):
                return parts[node.value.id]
            return self.generic_visit(node)
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            ast.copy_location(node, at)
    return Fill().visit(tree).body


def _leaves(body, only=None):
    """Does this code return, or leave or restart the loop around it? only=ast.Continue: is a restart the only way in which it does?"""
    found = set()

    def look(node, loop):
        if isinstance(node, (ast.Return, ast.Raise)) or isinstance(node, (ast.Break, ast.Continue)) and not loop:
            found.add(type(node))
        if not isinstance(node, (ast.FunctionDef, ast.Lambda)):
            for n in ast.iter_child_nodes(node):
                look(n, loop or isinstance(node, (ast.For, ast.While)))
    for node in body:
        look(node, False)
    return found == {only} if only else bool(found)


def _reads(node):
    """Names that are read here. What a comprehension calls its own numbers does not count."""
    out = set()

    def look(node, own):
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            own = own | {n.id for g in node.generators for n in ast.walk(g.target) if isinstance(n, ast.Name)}
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in own:
            out.add(node.id)
        for n in ast.iter_child_nodes(node):
            look(n, own)
    look(node, frozenset())
    return out


def _writes(nodes):
    """Names that get a new value here"""
    out, todo = set(), list(nodes)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
            continue
        if isinstance(node, ast.FunctionDef):
            out.add(node.name)
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out.add(node.id)
        todo += ast.iter_child_nodes(node)
    return out


class _Later(dict):
    """{id of an `if`: the names whose value is still read after it}. Found by going through the code from its end to its start."""
    def __init__(self, function, inner):
        self.always = inner  # read by a function inside, whenever that is called
        self.body(function.body, set(), set(), set())

    def body(self, body, out, out_loop, head):
        for s in reversed(body):
            out = self.one(s, out, out_loop, head)
        return out

    def one(self, s, out, out_loop, head):
        if isinstance(s, ast.If):
            self[id(s)] = self.get(id(s), set()) | out | self.always
            return _reads(s.test) | self.body(s.body, out, out_loop, head) | self.body(s.orelse, out, out_loop, head)
        if isinstance(s, (ast.For, ast.While)):
            end = self.body(s.orelse, out, out_loop, head)
            own, asked = (_writes([s.target]), _reads(s.iter)) if isinstance(s, ast.For) else (set(), _reads(s.test))
            top = end | (asked if isinstance(s, ast.While) else set())
            while True:
                new = top | (self.body(s.body, top, out, top) - own)
                if new == top:
                    return top | asked
                top = new
        if isinstance(s, (ast.Return, ast.Raise)):
            return _reads(s)
        if isinstance(s, (ast.Break, ast.Continue)):
            return out_loop if isinstance(s, ast.Break) else head
        if isinstance(s, ast.FunctionDef):
            return out - {s.name}
        return (out - _writes([s])) | _reads(s) | ({s.target.id} if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name) else set())


def _without_continue(body):
    """The body of a loop. `if a: continue` and then the rest becomes `if a: pass`, `else:` the rest. So both sides end at the same point.
    If a side goes on for some inputs and not for others, both sides get a copy of the rest."""
    for i, s in enumerate(body):
        if isinstance(s, ast.Continue):
            return body[:i] or [ast.copy_location(ast.Pass(), s)]
        if isinstance(s, ast.If) and _leaves([s], only=ast.Continue):
            rest = body[i + 1:]
            yes, no = (_without_continue(side if side and isinstance(side[-1], ast.Continue) else side + copy.deepcopy(rest)) for side in (s.body, s.orelse))
            return body[:i] + [ast.copy_location(ast.If(s.test, yes or [ast.copy_location(ast.Pass(), s)], no), s)]
    return body


class _Loops(ast.NodeTransformer):
    def visit_For(self, s):
        s.body = _without_continue(s.body)
        return self.generic_visit(s)
    visit_While = visit_For


def _returns(s): return any(isinstance(n, ast.Return) for n in _here(s))


def _here(s):
    """This statement and everything in it, without functions inside"""
    todo = [s]
    while todo:
        n = todo.pop()
        yield n
        if not isinstance(n, (ast.FunctionDef, ast.Lambda)):
            todo += ast.iter_child_nodes(n)


def _one_end(body):
    """The body of a function. `if a: return 1` and then the rest becomes `if a: return 1`, `else:` the rest. None if a loop returns, or if it can end without a return."""
    for i, s in enumerate(body):
        if isinstance(s, ast.Return):
            return body[:i] + [ast.copy_location(ast.Assign([ast.copy_location(ast.Name(OUT, ast.Store()), s)], s.value), s)] if s.value else None
        if _returns(s):
            if not isinstance(s, ast.If):
                return None
            rest = body[i + 1:]
            yes, no = _one_end(s.body + copy.deepcopy(rest)), _one_end(s.orelse + rest)
            return yes and no and body[:i] + [ast.copy_location(ast.If(s.test, yes, no), s)]
    return None


class _Returns(ast.NodeTransformer):
    """Functions that return in several places get one end"""
    def visit_FunctionDef(self, s):
        self.generic_visit(s)
        if any(isinstance(x, ast.If) and _returns(x) for x in s.body):
            size = sum(1 for _ in ast.walk(s))
            new = _one_end(copy.deepcopy(s.body))
            if new and sum(1 for x in new for _ in ast.walk(x)) < 4 * size + 200:  # the rest is copied when both sides can go on
                s.body = new + [ast.copy_location(ast.Return(ast.copy_location(ast.Name(OUT, ast.Load()), new[-1])), new[-1])]
        return s


class _Write(ast.NodeTransformer):
    """Turns the author's code into the copy"""
    def __init__(self, follower, function, file, space, prefix=""):
        self.follower, self.file, self.space, self.prefix, self.bound, self.helped = follower, file, space, prefix, [], False
        self.local = {a.arg for a in ast.walk(function) if isinstance(a, ast.arg)} | _writes(function.body)

    def new(self, node):
        self.follower.count += 1
        self.follower.lines[self.follower.count] = f"{os.path.basename(self.file)}:{node.lineno}"
        return self.follower.count

    def call(self, method, at, *args):
        node = ast.Call(ast.Attribute(ast.Name("__w", ast.Load()), method, ast.Load()), list(args), [])
        for n in node, node.func, node.func.value, *args:
            if not hasattr(n, "lineno"):
                ast.copy_location(n, at)
        return node

    def later(self, node):
        """Code that runs only if it is called"""
        return ast.copy_location(ast.Lambda(ast.arguments([], [], None, [], [], None, []), node), node)

    def shape(self, target):
        """The names in the target of an assignment or a loop: "x", or ("i", ("a", "b"))"""
        if isinstance(target, (ast.Tuple, ast.List)):
            return tuple(map(self.shape, target.elts))
        return target.id if isinstance(target, ast.Name) else "?"

    def text(self, name): return ast.Constant(self.prefix + name)

    # statements

    def body(self, body):
        out = []
        for s in body:
            got = self.visit(s)
            if not isinstance(s, (ast.For, ast.While, ast.FunctionDef)):
                out += _code("__w.start()", s)
            out += got if isinstance(got, list) else [got]
        return out

    def assign(self, target, value, at):
        if isinstance(target, ast.Name) and target.id == OUT:
            return [ast.copy_location(ast.Assign([target], value), at)]
        if isinstance(target, ast.Name):
            return _code(f"{target.id} = __w.name({self.prefix + target.id!r}, VALUE)", at, VALUE=value)
        if isinstance(target, (ast.Tuple, ast.List)):
            if all(isinstance(t, ast.Name) for t in target.elts):
                texts = tuple(self.prefix + t.id for t in target.elts)
                return _code(f"({' '.join(t.id + ',' for t in target.elts)}) = __w.names({texts!r}, VALUE)", at, VALUE=value)
            k = self.new(at)
            return _code(f"__v{k} = tuple(VALUE)", at, VALUE=value) + [s for i, t in enumerate(target.elts) for s in self.assign(t, _code(f"__v{k}[{i}]", at)[0].value, at)]
        if isinstance(target, ast.Subscript):
            k, place = self.new(at), self.visit(target)
            if any(isinstance(n, ast.Slice) for n in ast.walk(place.slice)):
                return _code("__w.write(LIST, PLACE, VALUE)", at, LIST=place.value, VALUE=value, PLACE=_slice(place.slice, at))
            return _code(f"__k{k} = PLACE\n__w.write(LIST, __k{k}, VALUE)", at, LIST=place.value, VALUE=value, PLACE=place.slice)  # the place first, so that the steps of the value know it
        return [ast.copy_location(ast.Assign([target], value), at)]

    def visit_Assign(self, s):
        value = self.visit(s.value)
        if len(s.targets) == 1:
            return self.assign(s.targets[0], value, s)
        k = self.new(s)
        return _code(f"__v{k} = VALUE", s, VALUE=value) + [one for t in s.targets for one in self.assign(t, _code(f"__v{k}", s)[0].value, s)]

    def visit_AnnAssign(self, s): return self.assign(s.target, self.visit(s.value), s) if s.value else []

    def visit_AugAssign(self, s):
        if isinstance(s.target, ast.Name):
            here, before = ast.copy_location(ast.Name(s.target.id, ast.Load()), s), []
        elif isinstance(s.target, ast.Subscript):  # the place is worked out once
            k, place = self.new(s), self.visit(ast.copy_location(ast.Subscript(s.target.value, s.target.slice, ast.Load()), s))
            before = _code(f"__a{k}, __k{k} = LIST, PLACE", s, LIST=place.value, PLACE=_slice(place.slice, s))
            here = _code(f"__a{k}[__k{k}]", s)[0].value
        else:
            return self.generic_visit(s)
        value = self.visit(s.value)
        new = self.call("add", s, here, value) if isinstance(s.op, ast.Add) else ast.copy_location(ast.BinOp(here, s.op, value), s)
        return before + _code(f"__w.write(__a{k}, __k{k}, VALUE)", s, VALUE=new) if before else self.assign(s.target, new, s)

    def visit_Expr(self, s):
        return ast.copy_location(ast.Expr(self.visit(s.value)), s)

    def visit_For(self, s):
        k = self.new(s)
        named = sorted(_writes([s.target]))
        bind = _code(f"({' '.join(n + ',' for n in named)}) = __w.names({tuple(self.prefix + n for n in named)!r}, ({' '.join(n + ',' for n in named)}))", s)
        turn = _code(f"__w.turn(__d{k}, {self.shape(s.target)!r}, ITEM)", s, ITEM=_again(s.target, s))
        loop = ast.copy_location(ast.For(s.target, self.visit(s.iter), turn + bind + self.body(s.body), self.body(s.orelse)), s)
        return _code(f"__d{k} = __w.enter()", s) + [loop] + _code(f"__w.leave(__d{k})", s)

    def visit_While(self, s):
        k = self.new(s)
        loop = ast.copy_location(ast.While(self.call("ask", s, self.test(s.test)), _code(f"__w.turn(__d{k}, (), ())", s) + self.body(s.body), self.body(s.orelse)), s)
        return _code(f"__d{k} = __w.enter()", s) + [loop] + _code(f"__w.leave(__d{k})", s)

    def visit_If(self, s):
        test, k, both = self.test(s.test), self.new(s), s.body + s.orelse
        why = "one side ends the calculation or the loop" if _leaves(both) else self._lasting(both)
        if why:
            self.follower.fixed[k] = why
            return ast.copy_location(ast.If(self.call("fork", s, ast.Constant(k), test), self.body(s.body), self.body(s.orelse)), s)
        named = tuple(sorted(_writes(both)))
        to, live = f"({' '.join(n + ',' for n in named)})", tuple(n for n in named if n in self.live[id(s)])
        return _code(f"""
__s{k} = __w.split({k}, TEST)
for __b{k} in __s{k}:
    {to} = __s{k}.begin({named!r}, locals())
    if __b{k}:
        YES
    else:
        NO
    __s{k}.end({named!r}, locals())
{to} = __s{k}.merge({named!r}, {live!r}, {self.prefix!r})""", s, TEST=test, YES=self.body(s.body), NO=self.body(s.orelse) or [ast.copy_location(ast.Pass(), s)])

    def _lasting(self, body):
        """Something in this code that cannot be undone, or None"""
        for s in body:
            for n in ast.walk(s):
                if isinstance(n, ast.stmt) and not isinstance(n, PLAIN):
                    return f"there is something in it that is not calculating (line {n.lineno})"
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
                    return f"it changes {ast.unparse(n)} (line {n.lineno})"
                if isinstance(n, ast.Call):
                    called = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
                    if called in CHANGES and called != "append":
                        return f"{called}() in it cannot be undone (line {n.lineno})"
        return None

    def visit_Return(self, s):
        value = self.visit(s.value) if s.value else ast.copy_location(ast.Constant(None), s)
        return ast.copy_location(ast.Return(self.call("back", s, value) if self.prefix else value), s)

    def visit_FunctionDef(self, s):
        held, live = (self.prefix, self.bound), getattr(self, "live", None)
        self.prefix, self.bound, self.live = f"{self.prefix}{s.name}.", [], _Later(s, _inner(s))
        texts = tuple(a.arg for a in s.args.posonlyargs + s.args.args + s.args.kwonlyargs)
        named = f"({' '.join(t + ',' for t in texts)})"
        s.body = _code(f"{named} = __w.called({self.prefix[:-1]!r}, {texts!r}, {named})", s) + self.body(s.body) + _code("return __w.back(None)", s)
        (self.prefix, self.bound), self.live = held, live
        return s

    # expressions

    def test(self, e):
        """An expression of which only the answer yes or no is needed"""
        if isinstance(e, ast.BoolOp):
            return self.logic(e, True)
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            return self.call("other", e, self.test(e.operand))
        return self.visit(e)

    def logic(self, e, decides):
        k = self.new(e)
        return self.call("logic", e, ast.Constant(k), ast.Constant("and" if isinstance(e.op, ast.And) else "or"), ast.Constant(decides), *[self.later(self.test(v) if decides else self.visit(v)) for v in e.values])

    def visit_BoolOp(self, e): return self.logic(e, False)
    def visit_IfExp(self, e): return self.call("choose", e, ast.Constant(self.new(e)), self.test(e.test), self.later(self.visit(e.body)), self.later(self.visit(e.orelse)))
    def visit_UnaryOp(self, e): return self.test(e) if isinstance(e.op, ast.Not) else self.generic_visit(e)
    def visit_Lambda(self, e): return e

    def outside(self, e, f):
        """A function that stands outside of the rule: its copy, if there is one"""
        if not isinstance(e.ctx, ast.Load) or not isinstance(f, types.FunctionType) or _helper(self.follower, f) is f:
            return e
        self.helped = True
        return _code("__w.helpers.get(F, F)", e, F=e)[0].value

    def visit_Name(self, e): return self.outside(e, None if e.id in self.local else self.space.get(e.id))

    def visit_Attribute(self, e):  # tools.clip
        module = self.space.get(e.value.id) if isinstance(e.value, ast.Name) and e.value.id not in self.local else None
        return self.outside(e, getattr(module, e.attr, None)) if isinstance(module, types.ModuleType) else self.generic_visit(e)

    def visit_Compare(self, e):
        if len(e.ops) == 1:
            return self.generic_visit(e)
        parts = [e.left, *e.comparators]  # a < b < c is a < b and b < c
        pairs = [ast.copy_location(ast.Compare(_again(a, e) if i else a, [op], [b]), e) for i, (a, op, b) in enumerate(zip(parts, e.ops, parts[1:]))]
        return self.logic(ast.copy_location(ast.BoolOp(ast.And(), pairs), e), False)

    def visit_Call(self, e):
        f = e.func
        word = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else None
        if word in ("min", "max"):
            python = isinstance(f, ast.Name) and word not in self.local and self.space.get(word, getattr(builtins, word)) is getattr(builtins, word)
            loop = len(e.args) == 1 and isinstance(e.args[0], (ast.ListComp, ast.GeneratorExp))
            if loop:  # every option keeps the whole numbers that made it
                e.args[0] = ast.copy_location(ast.GeneratorExp(e.args[0].elt, e.args[0].generators), e)
            if python or loop and isinstance(f, ast.Attribute) and f.value.id not in self.local and getattr(self.space.get(f.value.id), word, None) in (min_, max_):  # min, or bg.min
                e.func = self.call(word, f).func
        if isinstance(e.func, ast.Attribute) and e.func.attr == "append" and len(e.args) == 1:
            return self.call("append", e, self.visit(e.func.value), self.visit(e.args[0]))
        return self.generic_visit(e)

    def _comprehension(self, e):
        own = {n.id for g in e.generators for n in ast.walk(g.target) if isinstance(n, ast.Name)}
        for i, g in enumerate(e.generators):
            self.bound += [own] * bool(i)
            g.iter = self.call("each", g.iter, self.visit(g.iter), ast.Constant(self.shape(g.target)))
            if i:
                self.bound.pop()
        self.bound.append(own)
        for g in e.generators:
            g.ifs = [self.call("ask", x, self.test(x)) for x in g.ifs]
        for part in "key", "value", "elt":
            if hasattr(e, part):
                setattr(e, part, self.visit(getattr(e, part)))
        self.bound.pop()
        return e
    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comprehension

    def visit_Subscript(self, e):
        def mark(x):
            if isinstance(x, ast.Tuple):
                x.elts = [mark(y) for y in x.elts]
            elif isinstance(x, ast.BinOp):
                x.left, x.right = mark(x.left), mark(x.right)
            elif isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub) and not isinstance(x.operand, ast.Constant):
                x.operand = mark(x.operand)
            elif isinstance(x, (ast.Name, ast.Subscript)):
                bound = any(isinstance(n, ast.Name) and any(n.id in own for own in self.bound) for n in ast.walk(x))
                return self.call("index", x, ast.Constant(ast.unparse(x)), self.visit(x), ast.Constant(bound))
            else:
                return self.visit(x)
            return x
        e.value, e.slice = self.visit(e.value), mark(e.slice)
        return e


def _again(node, at):
    """A copy of an expression that is used twice"""
    new = ast.parse(ast.unparse(node), mode="eval").body
    for n in ast.walk(new):
        if hasattr(n, "lineno"):
            ast.copy_location(n, at)
    return new


def _slice(place, at):
    """What stands inside [ ] as a value: slice(1, 3) for 1:3"""
    class Say(ast.NodeTransformer):
        def visit_Slice(self, n):
            return _code("slice(A, B, C)", at, **{k: v or ast.copy_location(ast.Constant(None), at) for k, v in dict(A=n.lower, B=n.upper, C=n.step).items()})[0].value
    return Say().visit(place)


def _inner(function):
    """Names that functions inside this one read"""
    return {name for n in ast.walk(function) if n is not function and isinstance(n, (ast.FunctionDef, ast.Lambda)) for name in _reads(n)}


def _same(code, source):
    """Is this the source that the running code was made of?"""
    todo = [compile(source, code.co_filename, "exec", code.co_flags & __future__.annotations.compiler_flag, True)]
    while todo:
        c = todo.pop()
        if c == code:
            return True
        todo += [x for x in c.co_consts if isinstance(x, types.CodeType)]
    return False


def _read(base):
    """The function in its file. Raises CannotFollow if the copy could not do the same"""
    code = base.__code__
    file, source = os.path.basename(code.co_filename), linecache.getlines(code.co_filename)
    if not source:
        raise CannotFollow("its source cannot be read")
    function = next((n for n in ast.walk(ast.parse("".join(source))) if isinstance(n, ast.FunctionDef) and n.name == code.co_name and code.co_firstlineno == min([n.lineno, *[d.lineno for d in n.decorator_list]])), None)
    if function is None:
        raise CannotFollow("its source cannot be read")
    if not any(isinstance(n, ast.Assert) for n in ast.walk(function)) and not _same(code, "".join(source)):  # pytest changes every `assert`
        raise CannotFollow(f"{file} has changed since it was loaded")
    for n in ast.walk(function):
        if isinstance(n, UNREAD) or isinstance(n, ast.Starred) and isinstance(n.ctx, ast.Store) or isinstance(n, ast.Name) and n.id in ("locals", "vars", "eval", "exec"):
            raise CannotFollow(f"`{ast.unparse(n).split(chr(10))[0]}` in {file}:{getattr(n, 'lineno', function.lineno)} is not supported there")
    _Loops().visit(function)
    return _Returns().visit(function)


def _space(base):
    """The names that a function can read from outside"""
    space = dict(base.__globals__)
    for name, cell in zip(base.__code__.co_freevars, base.__closure__ or ()):
        try:
            space[name] = cell.cell_contents
        except ValueError:  # not written yet
            space.pop(name, None)
    return space


def _make(follower, base, function):
    """The function of the changed source, with everything that the original has around it"""
    function.decorator_list, function.returns, function.args.defaults, function.args.kw_defaults = [], None, [], [None] * len(function.args.kwonlyargs)
    for a in ast.walk(function.args):
        if isinstance(a, ast.arg):
            a.annotation = None
    code, free = base.__code__, base.__code__.co_freevars
    module = ast.parse(f"def __make({', '.join(('__w', *free))}):\n    pass\n    return {function.name}")
    module.body[0].body[0] = function
    ast.fix_missing_locations(module)
    space = {}
    exec(compile(module, code.co_filename, "exec"), base.__globals__, space)
    return space["__make"](follower, *[c.cell_contents for c in base.__closure__ or ()])


def _helper(follower, f):
    """The copy of a function that the rule calls, or f itself"""
    if f in follower.helpers:
        return follower.helpers[f]
    follower.helpers[f] = f
    file = os.path.realpath(f.__code__.co_filename)
    if hasattr(f, "__wrapped__") or file.startswith(LIBRARIES) and not file.startswith(PROGRAMS):
        return f
    try:
        function = _read(f)
    except (CannotFollow, OSError, SyntaxError) as e:
        follower.left[f.__name__] = str(e)
        return f
    worth = any(isinstance(n, WORTH) or isinstance(n, ast.Name) and n.id in ("min", "max") for n in ast.walk(function))
    taken = {g.__name__ for g in follower.helpers if g is not f}
    write = _Write(follower, function, f.__code__.co_filename, _space(f), f"{len(follower.helpers)}." if f.__name__ in taken else "")
    follower.helpers[f] = lambda *a, **named: follower.helpers[f](*a, **named)  # while it is read: it may call itself
    function = write.visit_FunctionDef(function)
    if not (worth or write.helped):
        follower.helpers[f] = f
        return f
    done = _make(follower, f, function)
    done.__defaults__, done.__kwdefaults__ = f.__defaults__, f.__kwdefaults__
    follower.helpers[f] = done
    return done


def _copy(follower, f):
    """Makes follower.copy from the source of f"""
    base = f
    while hasattr(base, "__wrapped__"):
        base = base.__wrapped__
    function = _read(base)
    changed = {n.value.id for n in ast.walk(function) if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)} | {n.func.value.id for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in CHANGES and isinstance(n.func.value, ast.Name)}
    given = [a.arg for a in function.args.posonlyargs + function.args.args + function.args.kwonlyargs]
    write = _Write(follower, function, base.__code__.co_filename, _space(base))
    write.live = _Later(function, _inner(function))
    begin = [s for name in given if name in changed for s in _code(f"{name} = __w.name({name!r}, {name})", function)]  # an input list that is written over
    function.body = begin + write.body(function.body)
    done = _make(follower, base, function)
    follower.source, follower.copy = ast.unparse(function), done
    if base is not f:  # bg.rule hands rows with places to the author's code as dicts
        from .program import Many

        @functools.wraps(done)
        def with_places(**named): return done(**{k: f.kinds[k].row(v) if isinstance(f.kinds[k], Many) else v for k, v in named.items()})
        follower.copy = with_places
