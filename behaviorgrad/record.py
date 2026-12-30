"""What a calculation does, written down step by step while it runs.

A step is one decision: bg.min, bg.max, bg.abs, bg.where, an `if`, or how often one number fits into another (`//` and `%`).
For every step the record holds what each option gives, which numbers it read, and what was written to memory.
Between two decisions there are only smooth formulas. So the slope of an option is true all the way to the next decision.

    first = bg.table()
    first[0] = 0
    first[j] = bg.min({i: first[i] + slow[i, j] for i in range(j)})      one step with j options. Option i reads first[i] and slow[i, j]

The program computes all of this anyway. Nothing is run twice and nothing is guessed.
"""
import ast
from collections import Counter
import inspect
import itertools
import linecache
import math
import operator
import os
import sys

from .number import TAPE, Fact, Num, Pair, _sub, author, lift, plain

INF = math.inf
MOST_FITS = 64  # options of one // or %


class NoSteps(TypeError):
    """This rule cannot be taught step by step. Says which line, and why."""


class NoDecision(NoSteps):
    """The whole rule is one formula, so there is nothing to cut into steps."""


def site():
    """The place in the author's code that is running, exact enough to tell two calls in one line apart: ("roads.py", 25, 48)"""
    f = author()
    return (f.f_code.co_filename, f.f_lineno, f.f_lasti) if f else ("unknown", 0, 0)


def follow(f, named, run):
    """run(named), which runs f, and also say which of the `return` lines of f ended it. Two of them are two formulas, even if both only add."""
    code, spot, before = inspect.unwrap(f).__code__, [("unknown", 0, 0)], sys.getprofile()

    def watch(frame, event, _):
        if event == "return" and frame.f_code is code:
            spot[0] = code.co_filename, frame.f_lineno, frame.f_lasti
    sys.setprofile(watch)
    try:
        return run(named), spot[0]
    finally:
        sys.setprofile(before)


def assigned():
    """What the author calls the table that is being made, and where in the line it is made: ("best", 27) for the second one in `here, best = bg.table(), bg.table()`"""
    f = author()
    if f is None:
        return "table", 0
    text, code = linecache.getline(f.f_code.co_filename, f.f_lineno), f.f_code
    spot = next(itertools.islice(code.co_positions(), f.f_lasti // 2, None), (0,) * 4)[2] if hasattr(code, "co_positions") else f.f_lasti
    column = (spot or 0) - (len(text) - len(text.lstrip()))
    try:
        line = ast.parse(text.strip()).body[0]
    except (SyntaxError, IndexError):
        return "table", column
    if isinstance(line, ast.Assign):
        for to in line.targets:
            pairs = zip(to.elts, line.value.elts) if isinstance(to, ast.Tuple) and isinstance(line.value, ast.Tuple) else [(to, line.value)]
            for name, made in pairs:
                if isinstance(name, ast.Name) and made.col_offset <= column < made.end_col_offset:
                    return name.id, column
    return "table", column


def names(tree):
    """The numbers that a formula reads, in the order in which it is written"""
    found, seen, todo = {}, set(), [tree]
    while todo:
        t = todo.pop()
        if isinstance(t, str):
            found[t] = None
        elif isinstance(t, tuple) and id(t) not in seen:  # parts can be shared, so look at each only once
            seen.add(id(t))
            todo += reversed(t[1:])
    return list(found)


class Cell:
    """A number in memory. key: its name inside formulas. table and index: its place. guard: the answers to every `if` on the way here that made two ways.
    nth: (table, how many tables this line had made before), if one line makes several, as in a loop. Then this number is the first part of the place.
    constant: its value if that stands in the code, such as first[0] = 0. It is there before the first step, like the inputs.
    life: [first, last] step that finds it in memory. Several, if it was gone in between"""
    __slots__ = "key", "table", "index", "guard", "value", "constant", "home", "smooth", "label", "nth", "spot", "life"

    def __init__(self, key, table, index, guard, value, constant=None, home=True, smooth=True, label=None):
        self.key, self.table, self.index, self.guard, self.value, self.constant, self.home, self.smooth, self.label, self.nth, self.life = key, table, index, guard, value, constant, home, smooth, label, None, []

    @property
    def name(self):
        if self.label:
            return self.label
        name, index = self.table.split(" ")[0], self.index
        if not self.home:  # the result of a decision that was not written to a place: named after its line
            name, index = f"{name.split('@')[0]} {self.table.split(' ')[1]}", index if index[-1] else index[:-1]
        return f"{name}[{','.join(map(str, index))}]" if index else name


class Step:
    """One decision. options: [(index, value, cells read)]. at: (the whole numbers that its line works with, how often this line ran since the last number was written, how many steps came before since then).
    If the names of the rule cannot be followed, the first of these is the place in a table that the step leads to. kind: min, max, fits (the smallest size counts), where, if or formula.
    by: for bg.where, the cell with left - right, the comparison, and whether it is between whole numbers. record, time: whose step it is, and which one there. outside: it is a block that cannot be looked into, see outside.py"""
    __slots__ = "line", "text", "kind", "options", "cell", "guard", "at", "by", "record", "time", "said", "nth", "outside"

    def __init__(self, line, text, kind, options, cell, guard, by, record):
        self.line, self.text, self.kind, self.options, self.cell, self.guard, self.by, self.record, self.time, self.at, self.said, self.nth, self.outside = line, text, kind, options, cell, guard, by, record, len(record.steps), (), None, None, False


class Record:
    """Hangs on a tape while a rule runs. enter(cell, value) may replace a value on its way into memory, which is how slopes between two decisions are taken.
    follower: knows the names, loops and functions of the rule (names.py). Without it only a bg.table gives numbers a place."""
    def __init__(self, enter=None, follower=None):
        self.enter, self.follower, self.inputs = enter or (lambda cell, value: value), follower, set()
        self.cells, self.live, self.steps, self.asks, self.guard, self.times, self.waiting, self.result = {}, {}, [], [], (), Counter(), [], None
        self.tables = Counter()  # how many tables every line has made

    # memory

    def _add(self, cell):
        self.cells[cell.key] = cell
        self._live(cell, (cell.table, cell.nth, cell.index) if cell.home or self.follower else cell.key, len(self.steps))

    def _live(self, cell, spot, start):
        """It is at this place from now on. What was there before is gone."""
        if (before := self.live.get(spot)) is not None and before is not cell:
            before.life[-1][1] = len(self.steps) - 1
        if not cell.life or cell.life[-1][1] is not None:
            cell.life.append([start, None])
        cell.spot = spot
        self.live[spot] = cell

    def _settle(self, cell, table, index, nth):
        """The result of a decision gets its place. What was there before is gone."""
        if self.live.get(cell.spot) is cell:
            del self.live[cell.spot]
        cell.table, cell.index, cell.nth, cell.home = table, index, nth, True
        self._live(cell, (table, nth, index), len(self.steps))

    def input(self, key, table, index, value, smooth, label):
        """An input is in memory from the start."""
        self._add(Cell(key, table, index, (), value, None, True, smooth, label))
        self.inputs.add(key)

    def write(self, table, index, value, spot=None, nth=None):
        """table[index] = value"""
        value = lift(value)
        found = self.cells.get(value.tree) if isinstance(value.tree, str) else None
        if found and not found.home and found.guard == self.guard:  # the result of the last decision: now it has a place
            self._settle(found, table, index, nth)
        elif not any(n in self.cells for n in names(value.tree)):  # a constant, such as first[0] = 0
            self.times[table, nth, index] += 1
            cell = Cell(f"{table}{nth and nth[1] or ''}{index}#{self.times[table, nth, index]}", table, index, self.guard, None, value.v)
            cell.nth = nth
            cell.value = self.enter(cell, value.v)
            self._add(cell)
            value = Num(cell.value, 0, value.span, value.whole, cell.key)
        else:
            value = self.step("formula", [((), value)], value, spot=spot)
            self._settle(self.cells[value.tree], table, index, nth)
        self._place(index, nth)
        return value

    def _place(self, index, nth=None):
        """Every decision since the last write was taken on the way to this place. So was its result, if it has no place of its own."""
        n = Counter()
        for before, step in enumerate(self.waiting if not self.follower else ()):
            step.at, step.nth = (tuple(index), n[step.line], before), nth
            if not step.cell.home:
                step.cell.index, step.cell.nth = (*index, n[step.line]), nth
            n[step.line] += 1
        self.waiting = []

    # decisions

    def step(self, kind, options, result, by=None, spot=None):
        """options: [(index, Num)]. result: what the program goes on with. Returns it as a number with a name of its own."""
        file, number, exact = spot or site()
        text = f"{os.path.basename(file)}:{number}"
        line = f"{text}@{exact}{self.follower.via if self.follower else ''} {kind}"
        n = self.times[line] = self.times[line] + 1
        read = [(index, option, [self.cells[k] for k in names(option.tree) if k in self.cells]) for index, option in options]
        if lost := next((c for _, _, cells in read for c in cells if self.live.get(c.spot) is not c), None):
            raise NoSteps(f"{text} reads {lost.name}, but something else was written there since. Keep the old number under another name")
        nth, place = sum(s.line == line for s in self.waiting), self.follower.place() if self.follower else ()
        if self.follower and self.follower.inside:  # both sides of an `if` run. No result before its end may be written over
            while (line, place, nth) in self.follower.made:
                nth += 1
            self.follower.made.add((line, place, nth))
        cell = Cell(f"{line}#{n}", line, (*place, nth) if self.follower else (), self.guard, None, home=False)
        cell.value = self.enter(cell, result.v)
        step = Step(line, text, kind, read, cell, self.guard, by, self)
        if self.follower:
            step.at = cell.index[:-1], nth, len(self.waiting)
        self.steps.append(step)
        self._add(cell)
        self.waiting.append(step)
        return Num(cell.value, 0, result.span, result.whole, cell.key)

    def margin(self, fact):
        """left - right of a comparison as a step. Its sign is the answer."""
        if isinstance(fact, Pair):  # are two answers the same? Each becomes 1 or 0 first
            n = _sub(lift(fact.a), lift(fact.b))
        else:
            n = Num(fact.n, 0, None, fact.whole, ("-",) + fact.tree[1:])
        n = self.step("if", [((), n)], n)
        self.steps[-1].said = self.say(fact, True), self.say(fact, False), fact.op, fact.whole
        return n, fact.op, fact.whole

    def say(self, fact, answer):
        """The comparison in words, with the names from the code: left <= 40"""
        text = fact.say(answer)
        for key in sorted((k for k in names(fact.tree) if k in self.cells and "#" in k), key=len, reverse=True):
            text = text.replace(key, self.cells[key].name)
        return text

    def ask(self, fact, answer):
        """The program branches here."""
        n, op, whole = self.margin(fact)
        self.asks.append((n.tree, op, whole, fact, answer))
        self.guard += answer,

    def where(self, fact, yes, no, result):
        n, op, whole = self.margin(fact)
        return self.step("where", [((0,), yes), ((1,), no)], result, (n.tree, op, whole))

    def fits(self, a, b, times):
        """How often b fits into a. Option k is right if a - k*b lies between 0 and b, so if a is closest to the middle, (k + 1/2)*b."""
        if b.span is None or a.span is None or b.span[0] <= 0 or not math.isfinite(a.span[0]) or not math.isfinite(a.span[1]):
            raise NoSteps(f"{os.path.basename(site()[0])}:{site()[1]}: a // b and a % b need known ranges, with b above 0")
        low, high = (math.floor(f(e / d for e in a.span for d in b.span)) for f in (min, max))
        if high - low >= MOST_FITS:
            raise NoSteps(f"{os.path.basename(site()[0])}:{site()[1]}: the second number can fit {low} to {high} times. More than {MOST_FITS} options are not taught")
        shift = .5 * (a.whole and b.whole)  # between whole numbers no option may be exactly on the edge
        return self.step("fits", [((k,), a - (k + .5) * b + shift) for k in range(low, high + 1)], Num(times, 0, (low, high), a.whole and b.whole))

    def finish(self, result, spot):
        """The value that the rule returns, and the line that returned it"""
        result = lift(result)
        if not (isinstance(result.tree, str) and result.tree in self.cells):
            result = self.write("result", (), result, spot)
        self._place(())
        self.result = result.tree
        if not self.cells[self.result].home:
            self.cells[self.result].label = self.cells[self.result].label or "result"

    def number(self, several):
        """Lines that make a table in every round of a loop: the round becomes part of the place."""
        for c in self.cells.values():
            if c.nth and c.nth[0] in several:
                c.index = c.nth[1], *c.index
        for s in self.steps:
            if s.nth and s.nth[0] in several:
                s.at = (s.nth[1], *s.at[0]), *s.at[1:]


class Table:
    """A table that the language can follow: bg.table(). Places are whole numbers, first[j], or several of them, near[i, j].
    outside: what a place holds that was never written, for example bg.INF, so that bg.min never picks it."""
    def __init__(self, start=None, outside=None, name=None):
        file, number, _ = site()
        called, column = assigned()
        self.name = f"{name or called} {os.path.basename(file)}:{number}:{column}"
        self.outside, self.data, self.nth, tape = outside, {}, None, TAPE.get()
        if tape is not None and tape.record is not None:
            self.nth = self.name, tape.record.tables[self.name]
            tape.record.tables[self.name] += 1
        follower = tape and tape.record and tape.record.follower
        for k, v in (start.items() if hasattr(start, "items") else enumerate(start or ())):
            if follower:  # one line writes all of them. Its steps are told apart by the places they lead to
                follower.loops.append([0, {f"start {n}": i for n, i in enumerate(self._index(k))}])
            self[k] = v
            if follower:
                follower.loops.pop()

    def _index(self, index):
        try:
            return tuple(operator.index(i) for i in index) if isinstance(index, tuple) else (operator.index(index),)
        except TypeError as e:
            raise TypeError(f"{self.name.split(' ')[0]}[{index}]: a place in a table is one or several whole numbers") from e

    def __setitem__(self, index, value):
        index, tape = self._index(index), TAPE.get()
        self.data[index] = tape.record.write(self.name, index, value, nth=self.nth) if tape is not None and tape.record is not None else value

    def __getitem__(self, index):
        index = self._index(index)
        if index in self.data:
            return self.data[index]
        if self.outside is None:
            raise KeyError(f"{self.name.split(' ')[0]}[{', '.join(map(str, index))}] was never written. For places outside, use bg.table(outside=bg.INF)")
        return self.outside

    place = _index
    def raw_get(self, place):
        from .names import UNSET
        return self.data.get(place, UNSET)

    def raw(self, place, value):
        """Without writing it down: while both sides of an `if` run"""
        from .names import UNSET
        self.data.pop(place) if value is UNSET else self.data.__setitem__(place, value)

    def __contains__(self, index): return self._index(index) in self.data
    def __len__(self): return len(self.data)
    def __iter__(self): return (k if len(k) > 1 else k[0] for k in self.data)
    def items(self): return zip(self, self.data.values())
    def keys(self): return list(self)
    def values(self): return list(self.data.values())
    def __repr__(self): return "{" + ", ".join(f"{k}: {plain(v)}" for k, v in self.items()) + "}"
