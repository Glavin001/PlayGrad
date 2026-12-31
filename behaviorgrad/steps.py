"""A student that calculates step by step, taught from the record of every step.

    bg.teach(shortest, budget=10, guide="steps")

The record (record.py) says of every option what it gives, which numbers it read, and the slope for each of them. The student has three parts for each line of code:
    look       which numbers does this option need?     a straight-line formula from (step, option) to a place in memory
    calculate  what does this option give?              a small network from the numbers read to one number
    choose     which option counts?                     a small network that gives every option a score
Where a simple rule gets every lesson right, it takes the place of the network (simple.py). It is also right for much longer inputs, a network is not.
The student writes the result of each step into its own memory and reads it from there later. It is told the list of steps, how many options each has, and the fixed numbers
in the formula of each option, such as (j - i) ** .8 in first[i] + slow[i, j] * (j - i) ** .8. What to do with them it has to learn.
After an `if` it goes on with the steps that follow from its own numbers.
"""
from collections import Counter
import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .calculation import compiled
from .number import TAPE, Pick, every, plain, show
from .record import NoDecision, NoSteps, Record, follow
from .simple import CLOSEST, LARGEST, NETWORK, Rules

FADE = .6    # part of the training after which student.rare costs nothing any more
HANDS = 128  # numbers that one option may read
TOLD = 12    # fixed numbers in the formula of an option that the student is told
FLAGS = 6    # the first options, and the first times that a line runs, are also told apart by name, not only by number
CROOKED = .1  # up to this share of the options of a line may read a number that no straight-line formula finds
FAR = 3      # numbers read count as they are up to this many times the largest distance from their mean in training
LOST = 5     # an option that is worse by more than this many standard deviations costs no more than that
WIDE = 2 ** 24  # from so many odds on (step, option, hand, number in memory) the student works them out one step at a time
KNOWN = 2 ** 18  # from so many on it does not practise looking if a rule already knows every place
WAYS = 12    # different answers of earlier `if`s that one line may depend on
SHOW = "steps", "options", "reads", "slopes"
MET = {"<": 0, "<=": 1, ">": 2, ">=": 3, "==": 4, "!=": 5}


def _formula(tree, names):
    return names.get(tree, tree) if isinstance(tree, str) else (tree[0], *(_formula(t, names) for t in tree[1:])) if isinstance(tree, tuple) else tree


def _fixed(tree, turned=False):
    """The numbers in a formula that the program itself brings along, in the order in which they stand there. One that something is divided by counts as 1 / number, so that it always multiplies."""
    if isinstance(tree, tuple):
        return [n for i, part in enumerate(tree[1:]) for n in _fixed(part, tree[0] == "/" and i == 1)]
    return [] if isinstance(tree, str) else [1 / float(tree) if turned and tree else float(tree)]


def _met(op, n, whole):
    """Does left - right = n answer yes? The student's n is never exact, so between whole numbers the border lies halfway."""
    half = jnp.where(whole, .5, 0.)
    return jnp.select([op == i for i in range(6)], [n < -half, n <= half, n > half, n >= -half, jnp.abs(n) <= half, jnp.abs(n) > half])


def _pile(v, n=64):
    """jnp.stack. In parts, because one stack of thousands takes minutes to compile"""
    return jnp.stack(v) if len(v) <= n else jnp.concatenate([jnp.stack(v[i:i + n]) for i in range(0, len(v), n)])


class Steps:
    """Every step of a rule, over all ways through it. What does not depend on the inputs is found once, the rest comes from values(rows)."""
    def __init__(self, f):
        self.rule = r = compiled(f)
        self.cells, self.steps, self.ids = [], [], {}
        self._trace = True
        jax.eval_shape(lambda x: self._run(x, None), jnp.zeros(len(r.names)))
        self._trace = False
        hands = max(len(reads) for s in self.steps for *_, reads in s.options)
        if hands > HANDS:
            s = next(s for s in self.steps for *_, reads in s.options if len(reads) == hands)
            raise NoSteps(f"{s.text}: one formula reads {hands} numbers. More than {HANDS} are not taught at once. Write results on the way into a bg.table")
        self.hands, self.none = hands, len(self.cells)
        self._values, self._plain = jax.jit(jax.vmap(self._one)), jax.vmap(lambda x: self._one(x, False))

    # one run

    def _run(self, x, nudge):
        r, w = self.rule, self.rule.follower
        inputs = r._numbers(x if nudge is None else x + nudge[:len(r.names)])

        def enter(cell, value):
            value = jnp.float32(value)
            if nudge is None or (cell.guard, cell.key) not in self.ids:  # not known: on a way that no input takes, such as xs[-1]
                return value
            return jax.lax.stop_gradient(value) + nudge[self.ids[cell.guard, cell.key]]

        def record():
            out = Record(enter, None if w.why else w)
            for n, name, (k, at, kind) in zip(inputs, r.names, r.parts):
                place = () if at is None else r.f.kinds[k].place(at)
                out.input(name, k, place, n.v, not isinstance(n, Pick), k if at is None else k + r.f.kinds[k].name(at))
            return out

        def run():
            book = TAPE.get().record
            book.finish(*follow(w.f if w.why else w.copy, r.named_numbers(inputs), w.run))
            return book
        paths = w.settled(lambda: every(run, record=record))
        if self._trace:
            self._merge([p.result for p in paths])
            if not any(s.kind != "formula" for s in self.steps) and not any(s.outside for s in self.steps):
                raise NoDecision(f"{r.f.__name__} has no decision, so it is one formula")
        cells, options, taken, results = [None] * len(self.cells), [None] * len(self.steps), [None] * len(self.steps), []
        for p in paths:
            book, yes = p.result, [jnp.bool_(True)]
            for *_, fact, answer in book.asks:
                yes.append(yes[-1] & (jnp.bool_(fact.truth) == answer))
            for c in book.cells.values():
                cells[self.ids[c.guard, c.key]] = jnp.float32(c.value)
            for s in book.steps:
                i = self.order[s.guard, s.cell.key]
                options[i], taken[i] = [jnp.float32(plain(o)) for _, o, _ in s.options], yes[len(s.guard)]
            results.append((yes[-1], cells[self.ids[book.cells[book.result].guard, book.result]]))
        wide = max(map(len, options))
        options = _pile([jnp.stack(o + [jnp.zeros(())] * (wide - len(o))) for o in options])
        out = results[-1][1]
        for yes, value in reversed(results[:-1]):
            out = jnp.where(yes, value, out)
        return options, (_pile(cells), _pile(taken), out)

    def _one(self, x, sloped=True):
        """(what every option gives, its slope for each number read, memory, steps on the way taken, result)"""
        nudge = jnp.zeros(len(self.cells))
        if not sloped:
            options, (cells, taken, out) = self._run(x, None)
            return options, jnp.zeros(self.reads.shape), cells, taken, out
        slope, (cells, taken, out) = jax.jacfwd(lambda nudge: self._run(x, nudge), has_aux=True)(nudge)
        options = self._run(x, nudge)[0]
        slope = jnp.take_along_axis(jnp.concatenate([slope, slope[..., :1] * 0], -1), jnp.asarray(self.reads), -1)
        return options, slope, cells, taken, out

    def values(self, x, at_once=None, slopes=True):
        """The same for many rows of inputs. slopes=False: leaves them at 0. Then nothing is compiled, which is much faster for a program with many steps"""
        at_once = at_once or (256 if slopes else 4096)
        parts = [jax.tree.map(np.asarray, (self._values if slopes else self._plain)(jnp.asarray(x[i:i + at_once]))) for i in range(0, len(x), at_once)]
        return [np.concatenate(v) for v in zip(*parts)]

    # what is the same in every run

    def _merge(self, books):
        """Ways that begin with the same answers share their first steps."""
        self.order, self.ways, self.answers = {}, [], {(): ()}
        several = {name for book in books for name, n in book.tables.items() if n > 1}
        for book in books:
            book.number(several)
        for book in books:
            for c in book.cells.values():
                if (c.guard, c.key) not in self.ids:
                    self.ids[c.guard, c.key] = len(self.cells)
                    self.cells.append(c)
            for s in book.steps:
                if (s.guard, s.cell.key) not in self.order:
                    self.order[s.guard, s.cell.key] = len(self.steps)
                    self.steps.append(s)

            def cell(key): return self.ids[book.cells[key].guard, key]
            asks = [(book.cells[key].table, answer) for key, *_, answer in book.asks]
            for n in range(1, len(asks) + 1):
                self.answers[tuple(answer for _, answer in asks[:n])] = tuple(asks[:n])
            self.ways.append(([(cell(key), MET[op], whole, answer) for key, op, whole, _, answer in book.asks], cell(book.result)))
            for s in book.steps:
                if s.by and isinstance(s.by[0], str):
                    s.by = cell(s.by[0]), MET[s.by[1]], s.by[2]
        self.constants = [float(c.constant or 0) for c in self.cells]  # such as first[0] = 0

    def _torn(self, line):
        """Pairs of steps where the student gets the same question and has to do something else: read other numbers, or put them into another formula. [(step, step, option)]"""
        asked, out = {}, []
        for i, s in enumerate(self.steps):
            for w, (index, value, reads) in enumerate(s.options):
                does = _formula(value.tree, {c.key: f"number {h + 1}" for h, c in enumerate(reads)}), [(c.table, c.index) for c in reads]
                before, k = asked.setdefault((line[i], s.at, index, w), (does, i))
                if before != does:
                    out.append((k, i, w))
        return out

    @functools.cached_property
    def lines(self):
        """The name of the line of every step. If an earlier `if` changes what a line does, it counts as one line for every answer:
        rate = .1 if x < 10 else .2      and later      x * rate"""
        line = [s.line for s in self.steps]
        decides = {}  # line -> the lines of the `if`s that make the difference
        for i, k, _ in self._torn(line):
            a, b = self.answers[self.steps[i].guard], self.answers[self.steps[k].guard]
            if differs := next((x[0] for x, y in zip(a, b) if x != y), None):
                decides.setdefault(line[i], set()).add(differs)
        for name, asks in decides.items():
            here = [i for i, l in enumerate(line) if l == name]
            key = {i: "".join("yes " if yes else "no " for l, yes in self.answers[self.steps[i].guard] if l in asks) for i in here}
            if len(set(key.values())) <= WAYS:
                for i in here:
                    line[i] = f"{name} after {key[i]}".strip()
        return line

    @functools.cached_property
    def torn(self):
        """What the student cannot learn: [(line, what it does after some answers, what it does after others)]"""
        out = {}
        for i, k, w in self._torn(self.lines):
            says = [show(_formula(self.steps[x].options[w][1].tree, {c.key: c.name for c in self.steps[x].options[w][2]})) for x in (i, k)]
            out.setdefault(self.steps[i].text, (self.steps[i].text, *says))
        return list(out.values())

    @functools.cached_property
    def reads(self):
        """[step, option, hand] -> the number in memory that is read. One after the last means none."""
        wide = max(len(s.options) for s in self.steps)
        out = np.full((len(self.steps), wide, max(1, max(len(reads) for s in self.steps for *_, reads in s.options))), len(self.cells))
        for i, s in enumerate(self.steps):
            for j, (_, _, reads) in enumerate(s.options):
                out[i, j, :len(reads)] = [self.ids[c.guard, c.key] for c in reads]
        return out


@functools.lru_cache(maxsize=None)
def steps_of(f): return Steps(f)


class Option(NamedTuple):
    index: tuple     # its key or number
    result: float
    reads: dict      # name of a number -> its value
    slopes: dict     # name of a number -> how the result of this option changes with it. None: this number has no slope


class View(NamedTuple):
    """One step of one run"""
    name: str        # what is written
    text: str        # line of code
    kind: str
    options: list
    result: float
    taken: object    # number of the option that counts
    answer: str      # for an `if`: the comparison that holds

    def __repr__(self):
        out = [f"{self.answer}   ({self.text} if)" if self.answer else f"{self.name} = {self.result:.4g}   ({self.text} {self.kind})"]
        for i, o in enumerate(self.options):
            read = ", ".join(f"{k} = {v:.4g} ({'no slope' if o.slopes[k] is None else format(o.slopes[k], '+.3g')})" for k, v in o.reads.items())
            what = " option " + ",".join(f"{v:g}" for v in o.index) if len(self.options) > 1 else ""
            out.append(f"  {'>' if i == self.taken else ' '}{what} gives {o.result:.4g}" + f"   from {read}" * bool(read))
        return "\n".join(out)


def views(f, inputs):
    """The steps of one run, in the order in which the program takes them"""
    s = steps_of(f)
    gives, slopes, memory, taken, _ = (v[0] for v in s.values(s.rule.rows([inputs])))
    out = []
    for i in np.flatnonzero(taken):
        step, options = s.steps[i], []
        for w, (index, _, reads) in enumerate(step.options):
            value = {c.name: float(memory[s.ids[c.guard, c.key]]) for c in reads}
            options.append(Option(index, float(gives[i, w]), value, {c.name: float(slopes[i, w, h]) if c.smooth else None for h, c in enumerate(reads)}))
        result, all_ = float(memory[s.ids[step.cell.guard, step.cell.key]]), gives[i, :len(options)]
        best = dict(min=all_.argmin, max=all_.argmax, abs=all_.argmax, fits=np.abs(all_).argmin).get(step.kind, lambda: 0)()
        if step.kind == "where":
            best = 1 - int(_met(jnp.int32(step.by[1]), jnp.float32(memory[step.by[0]]), step.by[2]))
        out.append(View(step.cell.name, step.text, step.kind, options, result, int(best), step.said and step.said[0 if _met(*(jnp.asarray(v) for v in (MET[step.said[2]], result, step.said[3]))) else 1]))
    return out


class Desk:
    """The questions of one rule in the form that the student gets them. like: the desk it was taught at, for the same program with more places.
    tell: does the student get the fixed numbers in the formulas?"""
    def __init__(self, f, like=None, tell=True):
        s = self.steps = steps_of(f)
        self.lines = like.lines if like else sorted(set(s.lines))
        self.tables = like.tables if like else sorted({c.table for c in s.cells}) + ["none"]
        if new := set(s.lines) - set(self.lines) or {c.table for c in s.cells} - set(self.tables):
            raise ValueError(f"the student never saw {sorted(new)[0]}")
        self.hands = like.hands if like else s.reads.shape[2]
        if s.reads.shape[2] > self.hands:
            raise ValueError(f"an option reads {s.reads.shape[2]} numbers here. The student was taught with {self.hands}")
        T, W, M = len(s.steps), s.reads.shape[1], len(s.cells)
        self.far = like.far if like else max(len(c.index) for c in s.cells) or 1
        self.at = like.at if like else max(len(x.at[0]) for x in s.steps) + 2
        self.names = like.names if like else max(len(i) for x in s.steps for i, *_ in x.options) or 1
        self.tell = like.tell if like else tell
        fixed = {(t, w): _fixed(o[1].tree)[:TOLD] if self.tell else [0.] for t, x in enumerate(s.steps) for w, o in enumerate(x.options)}
        told = np.zeros((T, W, like.few["told"].shape[2] if like else max(map(len, fixed.values()))), np.float32)
        for (t, w), v in fixed.items():
            told[t, w, :len(v)] = v[:told.shape[2]]
        pad = lambda v, n: list(v)[:n] + [0] * (n - len(v))
        where, name = np.zeros((T, W, self.at + self.names), np.float32), np.zeros((T, W, 2 * FLAGS), np.float32)
        ok, numbers, reads, gives = np.zeros((T, W), bool), np.zeros((T, W), int), np.full((T, W, self.hands), M), np.zeros((T, W), np.float32)
        for t, x in enumerate(s.steps):
            for w, (index, _, _) in enumerate(x.options):
                where[t, w] = pad(x.at[0], self.at - 2) + [*x.at[1:]] + pad(index, self.names)
                ok[t, w], gives[t, w] = True, index[0] if x.kind == "fits" else 0
                number = numbers[t, w] = index[0] if len(index) == 1 else w
                if 0 <= number < FLAGS:
                    name[t, w, int(number)] = 1
                if x.at[1] < FLAGS:
                    name[t, w, FLAGS + x.at[1]] = 1
        reads[:, :, :s.reads.shape[2]] = s.reads
        index = np.array([pad(c.index, self.far) for c in s.cells] + [[0] * self.far], np.float32)
        real = np.array([[i < len(c.index) for i in range(self.far)] for c in s.cells] + [[False] * self.far], np.float32)
        table = np.eye(len(self.tables), dtype=np.float32)[[self.tables.index(c.table) for c in s.cells] + [len(self.tables) - 1]]
        kind = np.array([dict(min=0, max=1, abs=1, fits=2, where=3).get(x.kind, 4) for x in s.steps])
        by = np.array([x.by or (0, 0, False) for x in s.steps])
        most = max(1, max(len(asks) for asks, _ in s.ways))
        ways = np.array([[*asks, *[(0, 0, False, -1)] * (most - len(asks))] for asks, _ in s.ways], np.int32).reshape(len(s.ways), most, 4)
        self.fits = like.fits if like else jnp.asarray([any(k == l and x.kind == "fits" for k, x in zip(s.lines, s.steps)) for l in self.lines])
        self.fixed = np.array(s.constants + [0.], np.float32)
        self.smooth = np.array([c.smooth for c in s.cells] + [False])
        self.few = {k: jnp.asarray(v) for k, v in dict(
            line=np.array([self.lines.index(l) for l in s.lines]), told=told, where=where, name=name, ok=ok, gives=gives, reads=reads, index=index, real=real, table=table,
            kind=kind, by=by[:, 0], op=by[:, 1], whole=by[:, 2].astype(bool), cell=np.array([s.ids[x.cell.guard, x.cell.key] for x in s.steps]), ways=ways, ends=np.array([c for _, c in s.ways])).items()}
        self.inputs, self.numbers = np.array([s.ids[(), n] for n in s.rule.names]), numbers
        books = {id(x.record): x.record for x in s.steps}
        self.book, self.time = np.array([list(books).index(id(x.record)) for x in s.steps]), np.array([x.time for x in s.steps])
        self.life = np.full((len(books), M + 1, max(len(c.life) for b in books.values() for c in b.cells.values()), 2), -1)
        self.life[:, M, 0] = 0, T
        for b, book in enumerate(books.values()):
            for c in book.cells.values():
                self.life[b, s.ids[c.guard, c.key], :len(c.life)] = [(first, T if last is None else last) for first, last in c.life]

    def sees(self, steps, cells):
        """Are these numbers in memory when these steps are taken?"""
        life, now = self.life[self.book[steps], cells], self.time[steps][..., None]
        return ((life[..., 0] <= now) & (now <= life[..., 1])).any(-1)

    @functools.cached_property
    def stays(self):
        """(places, keys, last, cells): every stay of a number in memory, sorted by record, place and first step. places: {(table, *index): number of the place}"""
        rows = np.concatenate([np.asarray(self.few["table"]).argmax(1)[:, None], np.asarray(self.few["index"])], 1)
        rows, place = np.unique(rows, axis=0, return_inverse=True)
        book, cell, k = np.nonzero(self.life[..., 1] >= self.life[..., 0].clip(0))
        keys = (book * len(rows) + place.reshape(-1)[cell]) * (len(self.time) + 2) + self.life[book, cell, k, 0]
        order = keys.argsort()
        return {tuple(r): i for i, r in enumerate(rows.tolist())}, keys[order], self.life[book, cell, k, 1][order], cell[order]

    def there(self, steps, goals):
        """Which number is at these places (table, *index) when these steps are taken? -1: none"""
        places, keys, last, cells = self.stays
        goals, back = np.unique(goals, axis=0, return_inverse=True)
        place, size = np.array([places.get(tuple(g), -1) for g in goals.tolist()], int)[back.reshape(-1)], len(self.time) + 2
        key = (self.book[steps] * len(places) + place) * size + self.time[steps]
        fits = lambda i: (place >= 0) & (i >= 0) & (keys[i] // size == key // size) & (last[i] >= self.time[steps])
        i = np.searchsorted(keys, key, "right") - 1
        while (older := fits(i - 1)).any():  # in a, b = b, a + b the old and the new b are there for a moment: the old one is meant
            i = i - older
        return np.where(fits(i), cells[i], -1)

    @functools.cached_property
    def parts(self):
        """Everything, also what only a network needs: which numbers are there at which step. That is large for long inputs"""
        T, M = len(self.steps.steps), len(self.steps.cells)
        return self.few | dict(sees=jnp.asarray(self.sees(np.arange(T)[:, None], np.arange(M + 1)[None])))

    def crooked(self):
        """What `look` cannot learn, because the place read does not follow from step and option by a straight-line formula, and another number that is there by then lies closer.
        [(line, share of its options that no formula gets right, one of these steps, its option, name of the number read)]"""
        q, out, s = {k: np.asarray(v) for k, v in self.parts.items()}, {}, self.steps
        for line in range(len(self.lines)):
            t, w = np.nonzero(q["ok"] & (q["line"] == line)[:, None])
            known = np.concatenate([np.ones((len(t), 1)), q["where"][t, w], q["name"][t, w]], 1)
            for hand in range(self.hands):
                cell = q["reads"][t, w, hand]
                places = np.concatenate([q["index"], 9 * q["table"]], 1)
                goal, off, near = places[cell], np.zeros(len(t)), np.zeros((len(t), len(places)))
                asked = np.concatenate([q["real"][cell] > 0, np.ones((len(t), len(self.tables)), bool)], 1)  # an option that reads nothing here needs no place
                for k, (column, here) in enumerate(zip(goal.T, asked.T)):
                    miss = np.ones(here.sum())
                    for _ in range(20 * bool(len(miss))):  # the formula that gets most of them right: whoever is far off counts less and less
                        count = 1 / np.maximum(miss, .01) ** .5
                        rule = np.linalg.lstsq(known[here] * count[:, None], column[here] * count, rcond=None)[0]
                        miss = np.abs(known[here] @ rule - column[here])
                    off[here] = np.maximum(off[here], miss)
                    if here.any():
                        counts = q["real"][:, k] > 0 if k < self.far else np.ones(len(places), bool)
                        near += (known @ rule[:, None] - places[:, k]) ** 2 * counts
                near = np.where(q["sees"][t], near, np.inf)
                off *= near[np.arange(len(t)), cell] > near.min(1) + 1e-6  # the only number that fits is found even by a bad formula
                share, i = (off > .5).mean(), off.argmax()
                if share > out.get(line, (0, 0))[1]:
                    step = s.steps[t[i]]
                    out[line] = step.text, float(share), step, step.options[w[i]][0], s.cells[cell[i]].name if cell[i] < s.none else "nothing"
        return list(out.values())

    def memory(self, x):
        """What is there before the first step: the inputs and constants such as first[0] = 0"""
        return jnp.asarray(self.fixed).at[self.inputs].set(x)


@functools.lru_cache(maxsize=None)
def obstacles(f):
    """Why the student could not learn this rule in steps, one sentence for every line that stands in the way. Known before any training."""
    try:
        s = steps_of(f)
        crooked = Desk(f).crooked()
    except NoDecision as e:
        return [str(e)]
    except (NoSteps, RuntimeError) as e:
        return [f"it cannot be taught step by step. {e}"]
    w = s.rule.follower
    why = w.because() + ". Pick what changes with bg.min, bg.max or bg.where, or write it into a bg.table" * (not w.apart)
    out = {line: f"{line} cannot be learned in steps: earlier `if`s decide whether it is {a} or {b}{why}" for line, a, b in s.torn}
    for line, share, step, option, name in crooked:
        if share > CROOKED:
            out.setdefault(line, f"{line} cannot be learned in steps: which number it reads follows no straight-line formula of step and option for {share:.0%} of them, for example {name} for {step.cell.name}" + f", option {','.join(map(str, option))}" * bool(option))
    return list(out.values())


class Parts:
    """look, calculate and choose, one set for every line of code. sizes: middle, spread and largest distance of the numbers that go in and come out, one per line.
    times: in a line whose fixed numbers change from option to option or from step to step, calculate also adds up products of a number read and a fixed number.
    A network alone would have to guess what (j - i) ** .8 does for roads longer than any it was taught with."""
    times = True

    def __init__(self, desk, sizes, width=64):
        self.desk, self.sizes, self.width = desk, sizes, width

    def init(self, key):
        d, width = self.desk, self.width
        L, F, a, b, c, e = len(d.lines), d.at + d.names, *jax.random.split(key, 4)

        def nets(key, *sizes):
            keys = jax.random.split(key, len(sizes) - 1)
            return [(jax.random.normal(k, (L, m, n)) * (1 if i < len(sizes) - 2 else .1) / math.sqrt(m), jnp.zeros((L, n))) for i, (k, m, n) in enumerate(zip(keys, sizes, sizes[1:]))]
        return dict(place=jax.random.normal(a, (L, d.hands, F, d.far)) * .1, places=jnp.zeros((L, d.hands, 2 * FLAGS, d.far)), start=jnp.zeros((L, d.hands, d.far)), sharp=jnp.zeros(()),
                    table=jax.random.normal(b, (L, d.hands, len(d.tables))) * .1, tables=jnp.zeros((L, d.hands, 2 * FLAGS, len(d.tables))),
                    **{"times": jnp.zeros((L, (d.hands + 1) * (d.few["told"].shape[2] + 1)))} if self.times else {},
                    calculate=nets(c, d.hands + F, width, width, 1), choose=nets(e, 1, width // 2, 1))

    def look(self, p, q, quick=False):
        """log odds [step, option, hand, number in memory]. quick: for one step of a program with very many numbers. Then they are not scaled to add up to 1"""
        l = q["line"]
        at = jnp.einsum("twf,thfd->twhd", q["where"], p["place"][l]) + jnp.einsum("twf,thfd->twhd", q["name"], p["places"][l]) + p["start"][l][:, None]
        table = jnp.einsum("twf,thfz->twhz", q["name"], p["tables"][l]) + p["table"][l][:, None]
        if quick:  # (at - index) ** 2 as one matrix product. Counted from the middle of the step, so that the numbers stay small where it matters
            middle = jnp.round(at.mean((0, 1, 2)))
            at, index = at - middle, q["index"] - middle
            near = 2 * at @ (index * q["real"]).T - at ** 2 @ q["real"].T - (index ** 2 * q["real"]).sum(-1)
        else:
            near = -((at[..., None, :] - q["index"]) ** 2 * q["real"]).sum(-1)
        odds = jnp.where(q["sees"][:, None, None], near * jnp.exp(p["sharp"]) + table @ q["table"].T, -1e9)
        return odds if quick else jax.nn.log_softmax(odds)

    def _net(self, p, line, x):
        for i, (w, b) in enumerate(p):
            x = x @ w[line] + b[line]
            x = jax.nn.softplus(x) if i < len(p) - 1 else x
        return x[..., 0]

    def calculate(self, p, line, where, read, told=None):
        """[option, hand] -> what each option gives. told: the fixed numbers in its formula"""
        z = self.sizes
        read, where = (read - z["read"][line]) / z["reads"][line], (where - z["where"][line]) / z["wheres"][line]
        most = FAR * z["most"][line]  # a number further out, such as 99 for "not reachable yet", only has to be known as far away
        read = jnp.where(jnp.abs(read) > most, jnp.sign(read) * (most + jnp.log1p(jnp.maximum(jnp.abs(read) - most, 0))), read)
        x = jnp.concatenate([read, jnp.broadcast_to(where, read.shape[:-1] + where.shape[-1:])], -1)
        gives = self._net(p["calculate"], line, x)
        if self.times and told is not None:
            told = jnp.where(z["varies"][line], (told - z["told"][line]) / z["tolds"][line], 0)
            one = jnp.ones(read.shape[:-1] + (1,))
            both = jnp.concatenate([read, one], -1)[..., None] * jnp.concatenate([jnp.broadcast_to(told, read.shape[:-1] + told.shape[-1:]), one], -1)[..., None, :]
            gives += both.reshape(*read.shape[:-1], -1) @ p["times"][line] * z["varies"][line].any()
        return gives * z["lefts"][line] + z["left"][line]

    def choose(self, p, line, ok, gives):
        """log odds of the options. It compares them with each other: every option minus the mean of all. Only for `//` and `%` it sees them as they are."""
        z = self.sizes
        mean = jnp.where(ok, gives, 0).sum(-1, keepdims=True) / jnp.maximum(ok.sum(-1, keepdims=True), 1)
        gives = (gives - jnp.where(self.desk.fits[line], z["give"][line], mean)) / z["gives"][line]
        return jax.nn.log_softmax(jnp.where(ok, self._net(p["choose"], line, gives[..., None]), -1e9))

    def rare(self, p):
        """What is allowed but costs a little. Telling options and steps apart by name: places that follow from the number of the option are learned that way.
        And a formula that uses the number of the step or option: numbers beyond those it was taught with would make it guess."""
        return jnp.abs(p["places"]).sum() + jnp.abs(p["tables"]).sum() + jnp.sqrt((p["calculate"][0][0][:, self.desk.hands:] ** 2).sum(-1) + 1e-12).sum() + (.1 * jnp.abs(p["times"][:, :-1]).sum() if self.times else 0)


class Plain(Parts):
    """The student without the products"""
    times = False


def calculated(student, p, q, line, at, read):
    """What the options at these places give: the straight part by its rule, the rest by the network"""
    if "slope" not in q:
        return student.calculate(p, line, q["where"][at], read, q["told"][at])
    gives, z = (read * q["slope"][at]).sum(-1) + q["rest"][at], student.sizes
    if q["factor"].shape[-1]:
        pairs = jnp.broadcast_to(q["pairs"][at], (*read.shape[:-1], *q["pairs"].shape[-2:]))
        gives += (q["factor"][at] * jnp.take_along_axis(read, pairs[..., 0], -1) * jnp.take_along_axis(read, pairs[..., 1], -1)).sum(-1)
    if "net" not in q:
        return gives
    where = jnp.where(q["same"][line], z["where"][line], q["where"][at])  # the mean of the lessons: the network cannot tell them apart
    return gives + jnp.where(q["net"][at], student.calculate(p, line, where, jnp.where(q["bent"][at], read, z["read"][line]), q["told"][at]), 0)


def alone(student, p, q, memory, soft=False, change=None):
    """The student works through the steps by itself. memory: only what is there before the first step. Returns (result, memory after the last step).
    soft: read and choose a mix by its odds, so that the whole way has a slope. Otherwise it takes what has the highest odds.
    change: (step, amount) is added to what the student writes at this step, and it goes on from there"""
    ruled = "at" in q
    wide = not ruled and math.prod(q["reads"].shape) * q["index"].shape[0] > WIDE

    def looks(t):
        odds = student.look(p, q | {k: q[k][t][None] for k in ("line", "where", "name", "sees")}, quick=True)[0]
        return jax.nn.softmax(odds) if soft else odds.argmax(-1)
    if not ruled and not wide:
        odds = student.look(p, q)
        hard, rest = odds.argmax(-1), jnp.exp(odds)

    def one(memory, t):
        line, ok = q["line"][t], q["ok"][t]
        gives = calculated(student, p, q, line, t, (looks(t) if wide else rest[t]) @ memory if soft else memory[q["at"][t] if ruled else looks(t) if wide else hard[t]])
        if ruled:
            gives, rule = jnp.where(q["round"][t], jnp.round(gives), gives), q["pick"][line]
            size = jnp.select([rule == LARGEST, rule == CLOSEST], [-gives, jnp.abs(gives)], gives)
            if "net" in q:
                size = jnp.where(rule == NETWORK, -student.choose(p, line, ok, gives), size)
            score = jnp.where(ok, -size, -jnp.inf)
        else:
            score = student.choose(p, line, ok, gives)
        best = (jnp.exp(score) * jnp.where(ok, gives, 0)).sum() if soft else gives[score.argmax()]
        fits = (jnp.exp(score) * q["gives"][t]).sum() if soft else q["gives"][t][score.argmax()]
        branch = jnp.where(_met(q["op"][t], memory[q["by"][t]], q["whole"][t]), gives[0], gives[min(1, gives.shape[0] - 1)])
        out = jnp.select([q["kind"][t] == 2, q["kind"][t] == 3, q["kind"][t] == 4], [fits, branch, gives[0]], best)
        if change is not None:
            out += jnp.where(t == change[0], change[1], 0.)
        return memory.at[q["cell"][t]].set(out), None
    memory = jax.lax.scan(one, memory, jnp.arange(len(q["line"])))[0]
    cell, op, whole, answer = jnp.moveaxis(q["ways"], -1, 0)
    fit = ((_met(op, memory[cell], whole) == answer) | (answer < 0)).all(1)
    return memory[q["ends"][fit.argmax()]], memory


class Taught(NamedTuple):
    student: object
    params: object
    desk: object
    history: list    # (updates, loss)
    finds: dict      # line of code -> share of the numbers it looks up right
    soft: bool
    kept: tuple = ()  # (updates, params) for every one of `stops`
    rules: object = None  # what a simple rule does, see simple.Rules
    left: dict = {}  # line of code -> what only a network can do there. Without any there was nothing to train

    def at(self, f=None):
        """(the questions of this program, everything the student needs to answer them). f: the same program with more places"""
        d = self.desk if f is None else Desk(f, like=self.desk)
        if self.rules is None:
            return d, d.parts
        plan = self.rules.plan(d)
        if (lost := (plan["at"] < 0) & np.asarray(d.few["ok"])[..., None]).any():
            for t, _, hand in zip(*np.nonzero(lost)):
                if (int(d.few["line"][t]), hand) in self.rules.place:
                    raise ValueError(f"{d.steps.steps[t].text}: what the student learned leads to a place that is not there in this size. Teach it with a larger size")
            plan["at"] = np.where(lost, np.asarray(self.student.look(self.params, d.parts).argmax(-1)), plan["at"])
        if not self.left:
            del plan["net"], plan["bent"]
        return d, d.few | {k: jnp.asarray(v) for k, v in plan.items()}

    def memory(self, x, f=None):
        """(answers, everything the student wrote on the way there) for many rows of inputs"""
        d, q = self.at(f)
        return jax.jit(jax.vmap(lambda x: alone(self.student, self.params, q, d.memory(x), self.soft)))(jnp.asarray(x))

    def on(self, x, f=None, change=None):
        """Answers for many rows of inputs. f: the same program with more places. change: (step, one amount for every row), see alone"""
        d, q = self.at(f)
        if change is None:
            return jax.jit(jax.vmap(lambda x: alone(self.student, self.params, q, d.memory(x), self.soft)[0]))(jnp.asarray(x))
        return jax.jit(jax.vmap(lambda x, by: alone(self.student, self.params, q, d.memory(x), self.soft, (change[0], by))[0]))(jnp.asarray(x), jnp.asarray(change[1], jnp.float32))

    def answer(self, f, **inputs):
        """The answer for one question of the same program with more places: student.steps.answer(add(20), a=[...], b=[...])"""
        return float(self.on(compiled(f).rows([inputs]), f)[0])

    def error(self, f=None, tests=1000, seed=0):
        """(average error on new inputs, standard deviation of the right results). f: the same program with more places"""
        rule = self.desk.steps.rule if f is None else compiled(f)
        x = rule.draw(np.random.default_rng(10 ** 6 + seed), tests)
        right = np.asarray(rule.results(x)) if f is None else np.array([float(plain(rule.f(**rule.named(v)))) for v in x])  # a long program takes long to compile
        return float(np.abs(np.asarray(self.on(x, f)) - right).mean()), float(right.std())


def shares(at, desk, seen):
    """For each line of code: the share of numbers that the student looks up right, over the options [step, option] that it has seen. at: where it looks"""
    q = desk.parts
    right = np.asarray((at == q["reads"]) & q["ok"][..., None])
    used = np.asarray((q["reads"] < desk.steps.none) & q["ok"][..., None]) & seen[..., None]
    line = np.asarray(q["line"])
    return {name: float((right & used)[line == i].sum() / max(1, used[line == i].sum())) for i, name in enumerate(desk.lines) if used[line == i].any()}


def _far(desk, memory, cells, line, ok, reads):
    """[step, option] -> does it read a fixed number that lies further from all others than their whole range, such as 99 for "not reachable yet"?
    Such numbers are kept out of the scale. Otherwise the others would all look the same."""
    still, far = np.concatenate([cells.std(0) < 1e-6, [False]]), np.zeros(ok.shape, bool)
    for i in range(len(desk.lines)):
        for hand in range(desk.hands):
            here = (line == i)[:, None] & ok & (reads[..., hand] < desk.steps.none)
            fixed, others = here & still[reads[..., hand]], here & ~still[reads[..., hand]]
            if fixed.any() and others.any():
                v, value = memory[:, reads[others][:, hand]], memory[0, reads[..., hand]]
                v = v[np.isfinite(v)]
                if len(v):
                    far |= fixed & ((value > 2 * v.max() - v.min()) | (value < 2 * v.min() - v.max()))
    return far


def teach(f, x, seed=0, show=SHOW, updates=None, rate=None, rows=64, width=64, student=Parts, verbose=False, stops=(), simple=True, tell=True, slope_weight=1.):
    """Learn from the runs with inputs x. show: what the student gets to see besides the result. All four is the default, the others are there to compare.
    stops: after these numbers of updates the student is kept as it is then, in .kept. It learns the same with and without them.
    simple: look for simple rules first, and train networks only for what they leave over. They need to be shown at least "steps", "options" and "reads". False: only networks.
        "inside": rules only for what the program itself does, and a network for every bg.outside
    slope_weight: how much the slopes count, compared with what an option gives
    tell: whether the student gets the fixed numbers in the formulas, such as the weights in w[k] * x[k]"""
    desk = Desk(f, tell=tell)
    q, n, updates, rate = desk.parts, len(x), updates or 3000, rate or 1e-2
    gives, slopes, cells, taken, results = desk.steps.values(x) if "slopes" in show else desk.steps.values(x, slopes=False)
    line, ok, reads, L = np.asarray(q["line"]), np.asarray(q["ok"]), np.asarray(q["reads"]), len(desk.lines)
    slopes = np.pad(slopes, ((0, 0),) * 3 + ((0, desk.hands - slopes.shape[3]),))
    memory = np.concatenate([cells, np.zeros((n, 1), np.float32)], 1)
    use = taken[:, :, None] & ok & np.isfinite(gives) & np.isfinite(slopes).all(3)
    gives, slopes = np.where(use, gives, 0), np.where(use[..., None], slopes, 0)
    read = memory[:, reads]
    far = _far(desk, memory, cells, line, ok, reads)
    rules, left, straight = None, {}, np.zeros_like(gives)
    if simple and {"steps", "options", "reads"} <= set(show):
        rules = Rules(desk, use, read, gives, memory[:, q["cell"]], slopes if "slopes" in show else None, blocks=simple != "inside")
        left, plan = rules.left(use), rules.plan(desk)
        q = q | {k: jnp.asarray(plan[k]) for k in ("slope", "rest", "pairs", "factor", "bent", "net", "same")}
        straight = (read * plan["slope"]).sum(-1) + plan["rest"]
        for k in range(plan["factor"].shape[-1]):
            one, two = (np.take_along_axis(read, np.broadcast_to(plan["pairs"][:, :, k, i], gives.shape)[..., None], -1)[..., 0] for i in (0, 1))
            straight += plan["factor"][:, :, k] * one * two
    near, seen = use & ~far, use.any(0)
    for i in range(L):
        if not near[:, line == i].any():
            near[:, line == i] = use[:, line == i]
    size = lambda v, w: ((v * w).sum(0) / max(w.sum(), 1), np.sqrt((((v - (v * w).sum(0) / max(w.sum(), 1)) ** 2) * w).sum(0) / max(w.sum(), 1)))
    some = lambda s: np.where(s > 1e-6, s, 1.).astype(np.float32)
    z = {k: [] for k in ("read", "reads", "where", "wheres", "told", "tolds", "give", "gives", "left", "lefts", "most")}
    def every(k, i):
        v = np.asarray(q[k])[line == i]
        return np.broadcast_to(v, (n, *v.shape)).reshape(n * v.shape[0] * v.shape[1], v.shape[2])
    varies = []
    for i in range(L):
        w = near[:, line == i].reshape(-1)[:, None].astype(np.float64)
        for a, b, v in ("read", "reads", read[:, line == i].reshape(-1, desk.hands)), ("where", "wheres", every("where", i)), ("told", "tolds", every("told", i)), ("give", "gives", gives[:, line == i].reshape(-1, 1)), ("left", "lefts", (gives - straight)[:, line == i].reshape(-1, 1)):
            m, s = size(v.astype(np.float64), w)
            z[a].append(m.astype(np.float32))
            z[b].append(some(s))
        varies.append(np.ptp(np.asarray(q["told"])[line == i][ok[line == i]], 0) > 1e-6)
        out = np.abs(read[:, line == i] - z["read"][i]) / z["reads"][i]
        z["most"].append(np.maximum(1, np.where(near[:, line == i][..., None], out, 0).max((0, 1, 2))).astype(np.float32))
    sizes = {k: jnp.asarray(np.stack(v)) for k, v in z.items()}
    sizes |= {k: sizes[k][:, 0] for k in ("give", "gives", "left", "lefts")} | dict(varies=jnp.asarray(np.stack(varies)))
    student = student(desk, sizes, width)
    todo = [i for i, name in enumerate(desk.lines) if not rules or name in left]  # the lines that still have something for a network to learn
    if rules and not left:  # nothing for a network to learn
        return Taught(student, student.init(jax.random.key(seed)), desk, [(0, 0.)], shares(plan["at"], desk, use.any(0)), False, (), rules)
    use = use & np.isin(line, todo)[None, :, None]
    share = np.stack([(use & (line == i)[None, :, None]).sum() for i in range(L)])          # every line of code counts the same, however often it runs
    weight = jnp.asarray(use / np.maximum(share, 1)[line][None, :, None] * n / L, jnp.float32)
    once = np.stack([(use.any(2) & (line == i)[None]).sum() for i in range(L)])
    each = jnp.asarray(use.any(2) / np.maximum(once, 1)[line][None] * n / L, jnp.float32)
    look = jnp.asarray(use.sum(0) / np.maximum(share, 1)[line][:, None] / L, jnp.float32)
    smooth = jnp.asarray(desk.smooth[reads] & ok[..., None])
    placed = rules is not None and not (plan["at"] < 0)[ok].any() and reads.size * memory.shape[1] > KNOWN
    pairs = [(*np.nonzero(ok & (line == i)[:, None]), np.flatnonzero(line == i)) for i in range(L)]
    kind, out_size, left_size, in_size = np.asarray(q["kind"]), sizes["gives"][q["line"]], sizes["lefts"][q["line"]], sizes["reads"][q["line"]]
    data = {k: jnp.asarray(v) for k, v in dict(x=x, gives=gives, slopes=slopes, memory=memory, read=read, y=results).items()}
    v = jnp.where(q["ok"], data["gives"], jnp.nan)
    worse = jnp.select([(kind == 0)[:, None], (kind == 1)[:, None], (kind == 2)[:, None]], [v - jnp.nanmin(v, 2, keepdims=True), jnp.nanmax(v, 2, keepdims=True) - v, jnp.abs(v) - jnp.nanmin(jnp.abs(v), 2, keepdims=True)], 0.)
    worse = jnp.where(q["ok"], worse, 0.) / out_size[:, None]
    data["worse"] = jnp.where(far, jnp.minimum(worse, LOST), worse)
    # what an option with such a number gives is judged in proportion to its size
    data["unit"] = left_size[:, None] * jnp.where(far, jnp.maximum(1., jnp.abs(data["gives"] - sizes["give"][q["line"]][:, None]) / (FAR * out_size[:, None])), 1.)
    data["written"] = data["memory"][:, q["cell"]]
    end = jnp.maximum(data["y"].std(), 1e-6)

    def loss(p, b, weight, each, cost):
        total = cost * student.rare(p)
        odds = None if placed else student.look(p, q)
        if "reads" in show and not placed:
            total -= (jnp.take_along_axis(odds, q["reads"][..., None], -1)[..., 0].sum(-1) * look).sum()
        if "steps" not in show:  # only the final result
            return total + (((jax.vmap(lambda x: alone(student, p, q, desk.memory(x), True)[0])(b["x"]) - b["y"]) / end) ** 2).mean()
        read = b["read"] if "reads" in show else jnp.einsum("twhm,nm->ntwh", jnp.exp(odds), b["memory"])
        gives, score, own_slopes = jnp.zeros(b["gives"].shape), jnp.zeros(b["gives"].shape), jnp.zeros(b["slopes"].shape)
        for l, (t, w, steps) in [(l, pairs[l]) for l in todo]:  # line by line, only the options that exist
            calc = lambda read: calculated(student, p, q, l, (t, w), read)
            gives = gives.at[:, t, w].set(calc(read[:, t, w]))
            if "slopes" in show:
                own_slopes = own_slopes.at[:, t, w].set(jax.grad(lambda read: calc(read).sum())(read[:, t, w]))
            if (kind[steps[0]] < 3):
                score = score.at[:, steps].set(student.choose(p, l, q["ok"][steps], gives[:, steps]))
        off = gives - b["written"][:, :, None]
        off = jnp.where(far, jnp.clip(off, -LOST * out_size[:, None], LOST * out_size[:, None]), off)
        mix = b["written"] + (jnp.exp(score) * jnp.where(q["ok"], off, 0)).sum(2)
        fits = (jnp.exp(score) * q["gives"]).sum(2)
        own = jnp.select([kind == 2, kind >= 3], [fits, 0.], mix)
        total += (jnp.where(kind >= 3, 0., (own - b["written"]) / jnp.where(kind == 2, 1., out_size)) ** 2 * each).sum(1).mean()
        if "options" in show:
            total += (((gives - b["gives"]) / b["unit"]) ** 2 * weight).sum((1, 2)).mean() + (jnp.exp(score) * b["worse"] * each[:, :, None]).sum((1, 2)).mean()
        else:  # without options, the result of a step is all there is to learn a formula from
            total += (jnp.where(kind >= 3, (gives[:, :, 0] - b["gives"][:, :, 0]) / out_size, 0.) ** 2 * each).sum(1).mean()
        if "slopes" in show:
            total += slope_weight * ((jnp.where(smooth, own_slopes - b["slopes"], 0) * in_size[:, None] / b["unit"][..., None]) ** 2 * weight[..., None]).sum((1, 2, 3)).mean()
        return total
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(optax.cosine_decay_schedule(rate, updates)))
    rows = min(rows, n)

    @jax.jit
    def go(params, held, keys, start):
        def one(c, now):
            key, done = now
            i = jnp.arange(n) if rows == n else jax.random.choice(key, n, (rows,), False)
            value, grad = jax.value_and_grad(loss)(c[0], jax.tree.map(lambda v: v[i], data), weight[i], each[i], .003 * jnp.maximum(1 - done / FADE, 0))
            step, held = opt.update(grad, c[1])
            return (optax.apply_updates(c[0], step), held), value
        return jax.lax.scan(one, (params, held), (keys, (start + jnp.arange(len(keys))) / updates))
    params = student.init(jax.random.key(seed))
    held, history, parts = opt.init(params), [], 10 if verbose else 1
    each_part = updates // parts
    keys = jnp.concatenate([jax.random.split(jax.random.fold_in(jax.random.key(seed), part), each_part) for part in range(parts)])
    ends, kept, done = {(part + 1) * each_part for part in range(parts)}, [(0, params)] if 0 in stops else [], 0
    for end in sorted(ends | {n for n in stops if 0 < n < len(keys)}):
        (params, held), losses = go(params, held, keys[done:end], done)
        done = end
        if end in stops:
            kept.append((end, params))
        if end in ends:
            history.append((end * updates // len(keys), float(losses[-1])))
            if verbose:
                print(f"{history[-1][0]:>6,} updates  loss {history[-1][1]:.4g}", flush=True)
    at = plan["at"] if placed else student.look(params, q).argmax(-1)
    if rules:
        at = jnp.where(plan["at"] < 0, at, plan["at"])
    return Taught(student, params, desk, history, shares(at, desk, seen), "reads" not in show, tuple(kept), rules, left)
