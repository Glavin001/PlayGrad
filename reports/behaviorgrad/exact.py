"""Seven tasks that language models get wrong, taught step by step and then checked completely: docs/research/language-models.md

    python reports/behaviorgrad/exact.py run multiplication 0      one task, one seed
    python reports/behaviorgrad/exact.py study OUT.jsonl           all tasks, three seeds
    python reports/behaviorgrad/exact.py table OUT.jsonl

First the student learns as bg.teach(rule) teaches it, from 50 runs of the program and 10 of another size. Then two things make it exact:
1. Every learned part is replaced by the simplest one that gets all lessons right.
       look       the whole-number formula with the fewest parts, found by trying them all
       choose     the largest, the smallest, or the one closest to 0
       calculate  a whole-number formula too, such as a + b + carry. Where there is none, as for a * b, it stays a network, without the inputs that no lesson needs
2. The program knows which values a number can have. So all cases of a step can be listed. A network gets those it does not get right as new lessons, until none is left.
A program of another size needs no new lessons. Three things are checked: every number is read from the right place, every formula was checked, and no value is outside the checked ranges.
If they hold, every step is right for every input, and so is the result.
"""
import functools
import itertools
import json
import os
import subprocess
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import behaviorgrad as bg
from behaviorgrad import steps
from behaviorgrad.calculation import compiled

RUNS, MORE, SEEDS, ASKED = 50, 10, 3, 200
Bit, Digit, Name = bg.Count(0, 1), bg.Count(0, 9), bg.Count(0, 199)


# The tasks. Each function takes a size and returns the program, a way to draw inputs, and the right numbers calculated in another way: {(table, place): value}

def parity(n):
    @bg.rule
    def parity(bit: bg.Many(Bit, n)):
        odd = bg.table({0: 0})
        for i in range(n):
            odd[i + 1] = bg.where(odd[i] == bit[i], 0, 1)
        return odd[n]
    return parity, lambda r: dict(bit=r.integers(0, 2, n)), lambda bit: {("odd", (i + 1,)): sum(bit[:i + 1]) % 2 for i in range(n)}


def addition(n):
    @bg.rule
    def addition(a: bg.Many(Digit, n), b: bg.Many(Digit, n)):  # the last digit comes first
        total, carry, digit = bg.table(), bg.table({0: 0}), bg.table()
        for i in range(n):
            total[i] = a[i] + b[i] + carry[i]
            carry[i + 1] = total[i] // 10
            digit[i] = total[i] % 10
        return carry[n]

    def draw(r):  # half of the problems have long chains of carries
        a, b = r.integers(0, 10, n), r.integers(0, 10, n)
        return dict(a=a, b=np.where(r.random(n) < .8, 9 - a, b) if r.random() < .5 else b)

    def right(a, b):
        digits = str(int("".join(map(str, a[::-1]))) + int("".join(map(str, b[::-1])))).zfill(n + 1)[::-1]
        return {("digit", (i,)): int(digits[i]) for i in range(n)} | {("carry", (n,)): int(digits[n])}
    return addition, draw, right


def multiplication(n):
    @bg.rule
    def multiplication(a: bg.Many(Digit, n), b: bg.Many(Digit, n)):  # as in school, the last digit comes first
        total, carry = bg.table(), bg.table({(i, 0): 0 for i in range(n)})
        out = bg.table({(-1, k): 0 for k in range(n)})
        for i in range(n):
            for j in range(n):
                total[i, j] = out[i - 1, i + j] + a[i] * b[j] + carry[i, j]
                carry[i, j + 1] = total[i, j] // 10
                out[i, i + j] = total[i, j] % 10
            out[i, i + n] = carry[i, n] + 0 * a[i]
        return out[n - 1, 2 * n - 1]

    def right(a, b):
        digits = str(int("".join(map(str, a[::-1]))) * int("".join(map(str, b[::-1])))).zfill(2 * n)[::-1]
        return {("out", (min(k, n - 1), k)): int(digits[k]) for k in range(2 * n)}
    return multiplication, lambda r: dict(a=r.integers(0, 10, n), b=r.integers(0, 10, n)), right


def arrows(size):
    """Arrows from a name to a name, in any order. Where am I after k of them?"""
    n, k = size

    @bg.rule
    def arrows(start: Name, here: bg.Many(Name, n), next: bg.Many(Name, n)):
        at, hit = bg.table(), bg.table()
        at[0] = start * 1
        for h in range(k):
            for j in range(n):
                hit[h, j] = bg.where(here[j] == at[h], next[j], -1)
            at[h + 1] = bg.max({j: hit[h, j] for j in range(n)})
        return at[k]

    def draw(r):
        here = r.permutation(200)[:n]
        return dict(start=here[0], here=here, next=r.permutation(here))

    def right(start, here, next):
        go, out = dict(zip(here, next)), {}
        for h in range(k):
            start = out["at", (h + 1,)] = go[start]
        return out
    return arrows, draw, right


def machine(length):
    """A machine with 4 states and 2 signs. Its table is part of the question: next[2 * state + sign]"""
    @bg.rule
    def machine(next: bg.Many(bg.Count(0, 3), 8), sign: bg.Many(Bit, length)):
        state, code, hit = bg.table({0: 0}), bg.table(), bg.table()
        for t in range(length):
            code[t] = state[t] * 2 + sign[t]
            for r in range(8):
                hit[t, r] = bg.where(code[t] == r, next[r], -1)
            state[t + 1] = bg.max({r: hit[t, r] for r in range(8)})
        return state[length]

    def right(next, sign):
        now, out = 0, {}
        for t, s in enumerate(sign):
            now = out["state", (t + 1,)] = next[2 * now + s]
        return out
    return machine, lambda r: dict(next=r.integers(0, 4, 8), sign=r.integers(0, 2, length)), right


def brackets(n):
    """0 is ( and 2 is ), 1 is [ and 3 is ]. Does every bracket have its partner?"""
    @bg.rule
    def brackets(s: bg.Many(bg.Count(0, 3), n)):
        good, wrap, both = bg.table({(i, i - 1): 1 for i in range(n + 1)}), bg.table(), bg.table()  # good[i, j]: is the part from i to j right by itself?
        for length in range(2, n + 1, 2):
            for i in range(n - length + 1):
                j = i + length - 1
                wrap[i, j] = bg.where(s[j] - s[i] == 2, good[i + 1, j - 1], 0)
                for m in range(i + 1, j - 1, 2):
                    both[i, m, j] = bg.min(good[i, m], good[m + 1, j])
                good[i, j] = bg.max(wrap[i, j], *[both[i, m, j] for m in range(i + 1, j - 1, 2)]) if length > 2 else wrap[i, j] + 0 * s[i]
        return good[0, n - 1]

    def fine(r, n):
        if n == 0:
            return []
        inside, kind = 2 * int(r.integers(0, n // 2)), int(r.integers(0, 2))
        return [kind, *fine(r, inside), kind + 2, *fine(r, n - 2 - inside)]

    def draw(r):
        s = fine(r, n)
        for i in r.integers(0, n, r.integers(1, 3) if r.random() < .5 else 0):  # half of them get one or two other brackets
            s[i] = int(r.integers(0, 4))
        return dict(s=s)

    def right(s):
        open_ = []
        for c in s:
            if c < 2:
                open_.append(c)
            elif not open_ or open_.pop() != c - 2:
                return {("good", (0, n - 1)): 0}
        return {("good", (0, n - 1)): int(not open_)}
    return brackets, draw, right


def formulas(k, start=3, mod=23):
    """a = 3, b = 7, c = 5, d = b * c, e = d - a, ... modulo 23. Every line may use all lines before it."""
    @bg.rule
    def formulas(name: bg.Many(Name, start + k), given: bg.Many(bg.Count(0, mod - 1), start), sign: bg.Many(bg.Count(0, 2), k), left: bg.Many(Name, k), right: bg.Many(Name, k)):
        value, l, r, x, y, raw = (bg.table(name=n) for n in ("value", "l", "r", "x", "y", "raw"))
        for i in range(start):
            value[i] = given[i] * 1
        for i in range(k):
            for j in range(start + i):
                l[i, j] = bg.where(name[j] == left[i], value[j], -1)
                r[i, j] = bg.where(name[j] == right[i], value[j], -1)
            x[i] = bg.max({j: l[i, j] for j in range(start + i)})
            y[i] = bg.max({j: r[i, j] for j in range(start + i)})
            raw[i] = bg.where(sign[i] == 0, x[i] + y[i], bg.where(sign[i] == 1, x[i] - y[i], x[i] * y[i]))
            value[start + i] = raw[i] % mod
        return value[start + k - 1]

    def draw(r):
        name = r.permutation(200)[:start + k]
        return dict(name=name, given=r.integers(0, mod, start), sign=r.integers(0, 3, k), left=[name[r.integers(0, start + i)] for i in range(k)], right=[name[r.integers(0, start + i)] for i in range(k)])

    def right(name, given, sign, left, right):
        value, out = dict(zip(name, given)), {}
        for i in range(k):
            a, b = value[left[i]], value[right[i]]
            value[name[start + i]] = out["value", (start + i,)] = (a + b, a - b, a * b)[sign[i]] % mod
        return out
    return formulas, draw, right


# name: (task, size taught with 50 runs, size taught with 10 runs, sizes asked about)
TASKS = dict(parity=(parity, 6, 4, (6, 100, 300)), addition=(addition, 3, 2, (3, 20, 100)), multiplication=(multiplication, 3, 2, (3, 8, 20)), arrows=(arrows, (6, 3), (4, 2), ((6, 3), (20, 16), (40, 16))),
             machine=(machine, 5, 3, (5, 50, 100)), brackets=(brackets, 6, 8, (6, 12, 20)), formulas=(formulas, 3, 2, (3, 10, 16)))


# 1. The simplest part that gets all lessons right

def formula(x, y):
    """The formula y = weights @ x + offset with whole or half numbers that uses as few parts of x as possible and is always right. None if there is none with up to 3."""
    varies = [i for i in range(x.shape[1]) if np.ptp(x[:, i]) > 0]
    for k in range(4):
        for some in itertools.combinations(varies, k):
            a = np.concatenate([x[:, some], np.ones((len(x), 1))], 1)
            w = np.round(np.linalg.lstsq(a, y, rcond=None)[0] * 2) / 2
            if np.abs(a @ w - y).max() < 1e-3:
                out = np.zeros(x.shape[1])
                out[list(some)] = w[:-1]
                return out, w[-1]


# The options of a line that share a formula. The first way that works counts. o: number of the option, n: how often the line has run on the way to this place
GROUPS = lambda o, n: 0, lambda o, n: min(o, 1), lambda o, n: 10 * min(n, 1), lambda o, n: 10 * min(n, 1) + min(o, 1), lambda o, n: o, lambda o, n: 10 * n, lambda o, n: 100 * n + o


def looks(desks, seen):
    """{(line, hand): (group, {group: (table, one formula for every part of the place)})}. seen: which [step, option] of every desk some lesson showed"""
    first, parts, out = desks[0], [{k: np.asarray(v) for k, v in d.parts.items()} for d in desks], {}
    for line in range(len(first.lines)):
        at = [np.nonzero(q["ok"] & s & (q["line"] == line)[:, None]) for q, s in zip(parts, seen)]
        option, x = np.concatenate([w for _, w in at]), np.concatenate([q["where"][a] for q, a in zip(parts, at)])
        times = x[:, first.at - 2].astype(int)
        for hand in range(first.hands):
            cells = [q["reads"][(*a, hand)] for q, a in zip(parts, at)]
            table, index = (np.concatenate([q[k][c] for q, c in zip(parts, cells)]) for k in ("table", "index"))
            for group in GROUPS:
                key, found = np.array([group(o, n) for o, n in zip(option, times)]), {}
                for g in np.unique(key):
                    place = [formula(x[key == g], index[key == g, i]) for i in range(first.far)]
                    if None in place or np.ptp(table[key == g].argmax(1)):
                        break
                    found[g] = int(table[key == g][0].argmax()), place
                else:
                    out[line, hand] = group, found
                    break
    return out


def places(rules, desk):
    """What these formulas read in a program of any size: [step, option, hand] -> number in memory, -1 if there is nothing at this place"""
    q = {k: np.asarray(v) for k, v in desk.parts.items()}
    at = {(int(table.argmax()), *map(float, index)): cell for cell, (table, index) in enumerate(zip(q["table"], q["index"]))}
    out = np.full(q["reads"].shape, desk.steps.none)
    for t, w in zip(*np.nonzero(q["ok"])):
        x, line = q["where"][t, w], int(q["line"][t])
        for hand in range(desk.hands):
            if (line, hand) in rules:
                group, found = rules[line, hand]
                table, place = found.get(group(w, int(x[desk.at - 2])), found[max(found)])
                out[t, w, hand] = at.get((table, *(float(a @ x + b) for a, b in place)), -1)
            else:
                out[t, w, hand] = -1
    return out


CHOOSE = lambda v, ok: jnp.where(ok, v, jnp.inf).argmin(-1), lambda v, ok: jnp.where(ok, v, -jnp.inf).argmax(-1), lambda v, ok: jnp.where(ok, jnp.abs(v), jnp.inf).argmin(-1)


# 2. All cases that can occur

def calculate(tree, v):
    """A formula of the program for many values at once"""
    if not isinstance(tree, tuple):
        return v[tree] if isinstance(tree, str) else float(tree)
    p = [calculate(t, v) for t in tree[1:]]
    return {"+": lambda a, b: a + b, "-": lambda a, b=None: -a if b is None else a - b, "*": lambda a, b: a * b}[tree[0]](*p)


def ranges(s):
    """[number in memory] -> (lowest, highest), from the declared ranges of the inputs and the formulas"""
    out = {s.ids[(), n]: (kind.low, kind.high) for n, (_, _, kind) in zip(s.rule.names, s.rule.parts)}
    out |= {i: (c.constant, c.constant) for i, c in enumerate(s.cells) if c.constant is not None}
    for t in s.steps:
        if t.kind == "if":  # left - right of a comparison. No formula reads it, only its sign counts
            continue
        low, high = zip(*(v.span for _, v, _ in t.options))
        among = dict(min=(min(low), min(high)), max=(max(low), max(high))).get(t.kind, (min(low), max(high)))
        out[s.ids[t.cell.guard, t.cell.key]] = (t.options[0][0][0], t.options[-1][0][0]) if t.kind == "fits" else among
    return out


def questions(desk, told):
    """Every different question of a program. [line] -> [(formula and what the network is told about step and option, ranges of the numbers read, step, option)]"""
    s, q, span = desk.steps, {k: np.asarray(v) for k, v in desk.parts.items()}, ranges(desk.steps)
    out = [[] for _ in desk.lines]
    for t, step in enumerate(s.steps):
        line = q["line"][t]
        for w, (_, value, reads) in enumerate(step.options):
            key = str(steps._formula(value.tree, {c.key: f"v{h}" for h, c in enumerate(reads)})), *map(float, told(line, w, q["where"][t, w]))
            within = [span[s.ids[c.guard, c.key]] for c in reads]
            if not covered(out[line], key, within):
                out[line].append((key, within, t, w))
    return out


def covered(known, key, within): return any(k == key and all(a <= c and d <= b for (a, b), (c, d) in zip(r, within)) for k, r, *_ in known)


def cases(desk, asked):
    """All values that the numbers of these questions can have: (numbers read, what is known about step and option, right result, number of the option)"""
    q, rows = {k: np.asarray(v) for k, v in desk.parts.items()}, []
    for _, within, t, w in asked:
        _, value, reads = desk.steps.steps[t].options[w]
        grid = np.stack([g.ravel() for g in np.meshgrid(*[np.arange(int(a), int(b) + 1) for a, b in within], indexing="ij")], 1).astype(np.float32) if within else np.zeros((1, 0), np.float32)
        right = calculate(steps._formula(value.tree, {c.key: f"v{h}" for h, c in enumerate(reads)}), {f"v{h}": grid[:, h] for h in range(len(reads))})
        rows.append((np.pad(grid, ((0, 0), (0, desk.hands - grid.shape[1]))), np.broadcast_to(q["where"][t, w], (len(grid), q["where"].shape[-1])), np.broadcast_to(np.float32(right), len(grid)), np.full(len(grid), w)))
    return [np.concatenate(v) for v in zip(*rows)]


class Exact:
    """What a taught student becomes. runs: the inputs it was taught with. more: [(the program in another size, inputs)]"""
    def __init__(self, taught, runs, more=()):
        d, self.student, self.desk = taught.desk, taught.student, taught.desk
        s, q, L = d.steps, {k: np.asarray(v) for k, v in d.parts.items()}, len(d.lines)
        gives, _, memory, taken, _ = s.values(runs)
        others = [(o := steps.Desk(f, like=d), np.asarray(o.steps.values(x)[3]).any(0)[:, None]) for f, x in more]
        self.rules = looks([d, *(o for o, _ in others)], [taken.any(0)[:, None], *(seen for _, seen in others)])
        self.kind = [next(x.kind for x, l in zip(s.steps, q["line"]) if l == line) for line in range(L)]
        self.choice, self.kept, self.report, self.straight = [0] * L, np.ones((L, q["where"].shape[-1]), bool), [None] * L, [None] * L
        layers = [(np.array(w), np.array(b)) for w, b in taught.params["calculate"]]
        numbers = np.concatenate([memory, np.zeros((len(runs), 1), np.float32)], 1)[:, q["reads"]]
        for line in range(L):
            here = q["line"] == line
            if self.kind[line] in ("min", "max", "abs", "fits"):
                written, ok = memory[:, q["cell"][here]], q["ok"][here]
                means = np.broadcast_to(q["gives"][here], gives[:, here].shape) if self.kind[line] == "fits" else gives[:, here]
                got = [np.take_along_axis(means, np.asarray(rule(gives[:, here], ok))[..., None], 2)[..., 0] for rule in CHOOSE]
                self.choice[line] = next(i for i, g in enumerate(got) if np.allclose(np.where(taken[:, here], g, 0), np.where(taken[:, here], written, 0), atol=1e-3))
            r, t, w = np.nonzero(taken[:, :, None] & q["ok"] & here[None, :, None])
            some = np.random.default_rng(0).permutation(len(r))[:20000]
            r, t, w = r[some], t[some], w[some]
            for groups in np.zeros(len(w), int), w:  # one formula for all options, or one for each
                found = [formula(np.concatenate([numbers[r, t, w], q["where"][t, w]], 1)[groups == g], gives[r, t, w][groups == g]) for g in range(groups.max() + 1)]
                if None not in found:
                    self.straight[line] = [np.stack(v) for v in zip(*found)]
                    break
            ask = jax.jit(lambda first: self.student.calculate({"calculate": [first, *layers[1:]]}, line, q["where"][t, w], numbers[r, t, w]))
            miss = lambda: float(((np.asarray(ask(layers[0])) - gives[r, t, w]) ** 2).mean())
            now, weights = miss(), layers[0][0]
            for i in sorted(range(self.kept.shape[1]), key=lambda i: np.abs(weights[line, d.hands + i]).sum() * (np.ptp(q["where"][t, w, i]) > 0)):
                before = weights[line, d.hands + i].copy()
                weights[line, d.hands + i] = 0
                if miss() > 1.5 * now + .0025:
                    weights[line, d.hands + i] = before
                else:
                    self.kept[line, i] = False
        self.layers = jax.tree.map(jnp.asarray, layers)
        self.asked = questions(d, self.told)
        for line in range(L):
            self._learn(line)

    def told(self, line, option, where):
        """What `calculate` is told about step and option"""
        if self.straight[line] is None:
            return where[self.kept[line]]
        weights = self.straight[line][0]
        return *[option] * (len(weights) > 1), *where[(weights[:, self.desk.hands:] != 0).any(0)]

    def _learn(self, line):
        """All cases of a line are answered. Those that a network gets wrong become lessons, until there are none."""
        read, where, right, option = cases(self.desk, self.asked[line])
        whole = all(v.whole for x, l in zip(self.desk.steps.steps, np.asarray(self.desk.parts["line"])) if l == line for _, v, _ in x.options)
        near = .45 if self.kind[line] == "fits" else .25 if whole else .01
        limit, slack = np.full(len(right), near, np.float32), np.zeros(len(right), bool)
        if self.kind[line] == "fits":  # the option closest to 0 counts. One that is far off only has to stay farther off than the right one can ever be
            _, group = np.unique(read, axis=0, return_inverse=True)
            best = np.full(group.max() + 1, np.inf)
            np.minimum.at(best, group.ravel(), np.abs(right))
            border = best.max() + .5
            slack, limit = np.abs(right) > border, np.maximum(near, near * np.abs(right) / border)
        says = jax.jit(lambda layers, read, where: self.student.calculate({"calculate": layers}, line, where, read))

        def wrong(layers):
            if self.straight[line] is None:
                own = np.concatenate([np.asarray(says(layers, read[i:i + 50000], where[i:i + 50000])) for i in range(0, len(read), 50000)])
            else:
                weights, start = (v[np.minimum(option, len(v) - 1)] for v in self.straight[line])
                own = (np.concatenate([read, where], 1) * weights).sum(1) + start
            miss = np.abs(own - right) >= near
            return miss & ~(slack & (np.abs(own) > border - .05)) if slack.any() else miss
        layers, lessons, rng = self.layers, np.zeros(len(read), bool), np.random.default_rng(0)
        off = first = wrong(layers)
        if self.straight[line] is not None and off.any():  # right for the lessons, but not for every case
            self.straight[line] = None
            self.asked[line] = questions(self.desk, self.told)[line]
            return self._learn(line)
        free = jnp.asarray(np.concatenate([np.ones((len(self.kept), self.desk.hands), bool), self.kept], 1))[..., None]
        held_still = lambda layers: [(jnp.where(free, layers[0][0], 0), layers[0][1]), *layers[1:]]
        if off.any():
            lessons[rng.choice(len(read), min(len(read), 2000), False)] = True
            data = [jnp.asarray(v) for v in (read, where, right, limit)]
            opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(optax.cosine_decay_schedule(5e-3, 4000)))

            def cost(layers, read, where, right, limit):
                miss = (self.student.calculate({"calculate": held_still(layers)}, line, where, read) - right) / limit
                return (miss ** 2).mean() + .1 * (miss ** 4).mean()

            @functools.partial(jax.jit, static_argnums=3)
            def go(layers, held, pick, many, key):
                def one(c, key):
                    i = pick[jax.random.randint(key, (min(4096, many),), 0, many)]
                    step, held = opt.update(jax.grad(lambda layers: jnp.log(cost(layers, *(v[i] for v in data)) + 1e-6))(c[0]), c[1])
                    return (optax.apply_updates(c[0], step), held), None
                return jax.lax.scan(one, (layers, held), jax.random.split(key, 1000))[0]
            held = opt.init(layers)
            for part in range(4):
                lessons |= off
                pick = np.flatnonzero(lessons)
                layers, held = go(layers, held, jnp.asarray(pick), len(pick), jax.random.key(part))
                off = wrong(held_still(layers))
                if not off.any():
                    break
        if off.any():  # the last ones: all cases at once, with a method that comes closer
            lessons[:] = True
            last, whole_cost = optax.lbfgs(), lambda layers: cost(layers, *data)
            both = optax.value_and_grad_from_state(whole_cost)

            @jax.jit
            def more(layers, held):
                def one(c, _):
                    value, grad = both(c[0], state=c[1])
                    step, held = last.update(grad, c[1], c[0], value=value, grad=grad, value_fn=whole_cost)
                    return (optax.apply_updates(c[0], step), held), None
                return jax.lax.scan(one, (layers, held), None, 250)[0]
            held = last.init(layers)
            for _ in range(24):
                layers, held = more(layers, held)
                off = wrong(held_still(layers))
                if not off.any():
                    break
        self.layers = held_still(layers)
        self.report[line] = dict(line=self.desk.lines[line].split("@")[0] + " " + self.kind[line], by="network" if self.straight[line] is None else "formula", cases=len(read), wrong_before=int(first.sum()), wrong=int(off.sum()), lessons=int(lessons.sum()))

    def on(self, f):
        """For the same program in any size: (whether it is proven, why not, a function from rows of inputs to the numbers in memory after the last step)"""
        d = steps.Desk(f, like=self.desk)
        q, s, read, choice, L = d.parts, d.steps, places(self.rules, d), jnp.asarray(self.choice), range(len(d.lines))
        why = []
        if n := int(((read != np.asarray(q["reads"])) & np.asarray(q["ok"])[..., None]).sum()):
            why.append(f"{n} numbers are read from the wrong place")
        if n := sum(not covered(self.asked[line], key, within) for line, asked in enumerate(questions(d, self.told)) for key, within, *_ in asked):
            why.append(f"{n} questions were not among those checked")
        if n := sum(r["wrong"] for r in self.report):
            why.append(f"{n} cases are still wrong")
        wide = q["where"].shape[1]
        exact = [self.straight[line] or [np.zeros((1, d.hands + q["where"].shape[-1])), np.zeros(1)] for line in L]
        weights, start = (jnp.asarray(np.stack([x[i][np.minimum(np.arange(wide), len(x[i]) - 1)] for x in exact]), jnp.float32) for i in (0, 1))
        by_formula = jnp.asarray([x is not None for x in self.straight])
        whole, read = jnp.asarray([all(v.whole for _, v, _ in x.options) for x in s.steps]), jnp.asarray(np.maximum(read, 0))

        def one(memory, t):
            line, ok, kind = q["line"][t], q["ok"][t], q["kind"][t]
            seen = jnp.concatenate([memory[read[t]], q["where"][t]], -1)
            gives = jnp.where(by_formula[line], (weights[line] * seen).sum(-1) + start[line], self.student.calculate({"calculate": self.layers}, line, q["where"][t], memory[read[t]]))
            gives = jnp.where(whole[t] & (kind != 2), jnp.round(gives), gives)  # the program says that these are whole numbers
            pick = jnp.stack([rule(gives, ok) for rule in CHOOSE])[choice[line]]
            branch = jnp.where(steps._met(q["op"][t], memory[q["by"][t]], q["whole"][t]), gives[0], gives[min(1, len(gives) - 1)])
            return memory.at[q["cell"][t]].set(jnp.select([kind == 2, kind == 3, kind == 4], [q["gives"][t][pick], branch, gives[0]], gives[pick])), None
        return d, why, jax.jit(jax.vmap(lambda x: jax.lax.scan(one, d.memory(x), jnp.arange(len(q["line"])))[0]))


# The trial

def plain(inputs): return {k: [int(i) for i in v] if np.ndim(v) else int(v) for k, v in inputs.items()}


def right_ones(d, memory, inputs, right):
    """In how many problems all numbers of the answer are right"""
    at = {(c.table.split(" ")[0], c.index): i for i, c in enumerate(d.steps.cells)}
    return sum(all(abs(m[at[k]] - v) < .5 for k, v in right(**i).items()) for m, i in zip(np.asarray(memory), inputs))


def run(name, seed):
    task, size, other, sizes = TASKS[name]
    began, rng = time.time(), np.random.default_rng(seed)
    (f, draw, _), (g, draw_other, _) = task(size), task(other)
    x, y = compiled(f).rows([plain(draw(rng)) for _ in range(RUNS)]), compiled(g).rows([plain(draw_other(rng)) for _ in range(MORE)])
    taught = steps.teach(f, x, seed, student=steps.Plain, simple=False)
    out = dict(task=name, seed=seed, taught=size, seconds_teach=round(time.time() - began), sizes=[])
    exact = Exact(taught, x, [(g, y)])
    out |= dict(lines=exact.report, seconds=round(time.time() - began))
    for size in sizes:
        f, draw, right = task(size)
        began, rng = time.time(), np.random.default_rng(10 ** 6 + seed)
        d, why, go = exact.on(f)
        now = dict(size=size, steps=len(d.steps.steps), proven=not why, why=why, seconds_proof=round(time.time() - began, 1))
        inputs = [plain(draw(rng)) for _ in range(ASKED)]
        rows = jnp.asarray(compiled(f).rows(inputs))
        now["right"] = right_ones(d, go(rows), inputs, right)
        if size != sizes[-1]:  # as bg.teach leaves it. The largest size would need too much memory
            now["right_before"] = right_ones(d, jax.jit(jax.vmap(lambda x: steps.alone(taught.student, taught.params, d.parts, d.memory(x))[1]))(rows), inputs, right)
        out["sizes"].append(now)
    return out


def study(path, at_once=int(os.environ.get("AT_ONCE", 3))):
    jobs, running = [(t, s) for s in range(SEEDS) for t in TASKS], []
    with open(path, "a") as out:
        while jobs or running:
            while jobs and len(running) < at_once:
                running.append(subprocess.Popen([sys.executable, __file__, "run", *map(str, jobs.pop(0))], stdout=subprocess.PIPE, text=True))
            if done := next((p for p in running if p.poll() is not None), None):
                running.remove(done)
                out.write(done.stdout.read())
                out.flush()
            time.sleep(.2)


def table(path):
    rows = [json.loads(line) for line in open(path)]
    print(f"| Task | Size | Steps | Proven | Right of {ASKED}, each seed | Before the two changes |\n|---|---|---:|---|---|---|")
    for name in TASKS:
        mine = sorted((r for r in rows if r["task"] == name), key=lambda r: r["seed"])
        for i, first in enumerate(mine[0]["sizes"] if mine else []):
            now = [r["sizes"][i] for r in mine]
            print(f"| {name} | {first['size']}{', taught' if first['size'] == mine[0]['taught'] else ''} | {first['steps']} | {sum(n['proven'] for n in now)} of {len(now)} | {', '.join(str(n['right']) for n in now)} | {', '.join(str(n.get('right_before', 'not run')) for n in now)} |")
    for r in rows:
        print(r["task"], r["seed"], f"{r['seconds_teach']} s to teach, {r['seconds']} s in all.", sum(v["cases"] for v in r["lines"]), "cases,", sum(v["wrong_before"] for v in r["lines"]), "wrong at first,", sum(v["wrong"] for v in r["lines"]), "in the end,", sum(v["lessons"] for v in r["lines"]), "single lessons.", [w for n in r["sizes"] for w in n["why"]][:2])


if __name__ == "__main__":
    what, *args = sys.argv[1:]
    if what == "run":
        print(json.dumps(run(args[0], int(args[1])), default=int), flush=True)
    else:
        dict(study=study, table=table)[what](*args)
