"""The simplest rule that gets every lesson right, for each part of the student in steps.py. A network is right where it was taught. A simple rule is also right far beyond.

    place      which number does an option need?   a whole-number formula of step and option, such as "row i - 1, column j"
    straight   what does an option give?           The gradient says it: if the slope for a number read is the same in every lesson, or follows from a fixed number
                                                   in the formula, this part is a straight line. It holds for every number, however large.
                                                   What is left over, such as a * b * c, stays with the network, and only that
    pick       which option counts?                the smallest, the largest, or the one closest to 0

Every rule is checked against all lessons. Where none is right, the network does it as before.
Without the gradient only a line that is straight as a whole can be found, by fitting all its numbers at once.
"""
import itertools

import numpy as np

PARTS = 3      # a formula for a place, or for what the straight parts leave over, has at most so many parts
LESSONS = 4000  # a formula is fitted to at most so many lessons, and then checked with all
SMALLEST, LARGEST, CLOSEST, NETWORK = range(4)
# The options of a line that share a formula. The first way that works counts. o: number of the option, n: how often the line has run on the way to this place
GROUPS = lambda o, n: 0 * o, lambda o, n: np.minimum(o, 1), lambda o, n: 10 * np.minimum(n, 1), lambda o, n: 10 * np.minimum(n, 1) + np.minimum(o, 1), lambda o, n: o, lambda o, n: 10 * n, lambda o, n: 100 * n + o
OPTIONS = GROUPS[0], GROUPS[1], GROUPS[4]


def formula(x, y, near, whole=False):
    """(weights, start) with y = x @ weights + start for every row, from as few columns of x as possible. None if there is none with up to PARTS of them. whole: only whole and half numbers"""
    varies = [i for i in range(x.shape[1]) if np.ptp(x[:, i]) > 1e-9]
    for k in range(PARTS + 1):
        for some in itertools.combinations(varies, k):
            a = np.concatenate([x[:, some], np.ones((len(x), 1))], 1)
            w = np.linalg.lstsq(a, y, rcond=None)[0]
            w = np.round(w * 2) / 2 if whole else w
            if (np.abs(a @ w - y) <= near).all():
                out = np.zeros(x.shape[1])
                out[list(some)] = w[:-1]
                return out, w[-1]


def fitted(x, y, near):
    """(weights, start) as in formula, from any number of columns: all of them first, then without each one that is not needed"""
    keep = [i for i in range(x.shape[1]) if np.ptp(x[:, i]) > 1e-9]

    def fit(keep):
        a = np.concatenate([x[:, keep], np.ones((len(x), 1))], 1)
        w = np.linalg.lstsq(a, y, rcond=None)[0]
        return w if (np.abs(a @ w - y) <= near).all() else None
    if len(x) <= len(keep) + 1 or (w := fit(keep)) is None:
        return None
    for i in sorted(keep, key=dict(zip(keep, np.abs(w[:-1]) * x[:, keep].std(0))).get):
        if (less := fit([k for k in keep if k != i])) is not None:
            keep, w = [k for k in keep if k != i], less
    out = np.zeros(x.shape[1])
    out[keep] = w[:-1]
    return out, w[-1]


class Straight:
    """What some options of a line give: read @ slopes + rest. slopes: [hand] -> (weights for the fixed numbers, start) or None if the network has to do it.
    rest: (weights for the fixed numbers and for step and option, start) or None"""
    def __init__(self, slopes, rest): self.slopes, self.rest = slopes, rest

    done = property(lambda self: self.rest is not None and None not in self.slopes)

    def lines(self, told, where):
        """For many options at once: (slope for each hand, what is added, which hands the network reads, whether it is asked at all)"""
        slope = np.stack([told @ s[0] + s[1] if s else np.zeros(len(told)) for s in self.slopes], 1)
        rest = np.concatenate([told, where], 1) @ self.rest[0] + self.rest[1] if self.rest else np.zeros(len(told))
        return slope, rest, np.broadcast_to([s is None for s in self.slopes], slope.shape), np.full(len(told), not self.done)


def straight(read, there, gives, told, where, slopes=None, smooth=None):
    """The straight part of what these options give. read, there, slopes, smooth: [lesson, hand]. slopes None: the student is not shown the gradient"""
    hands, near = range(read.shape[1]), 2e-5 * (1 + np.abs(gives) + np.abs(read).sum(1))
    if slopes is None:
        x = np.concatenate([read, (read[:, :, None] * told[:, None]).reshape(len(read), -1), told, where], 1)
        some = np.random.default_rng(0).permutation(len(x))[:LESSONS]
        found = fitted(x[some], gives[some], near[some])
        if found is None or (np.abs(x @ found[0] + found[1] - gives) > near).any():
            return Straight([None] * len(hands), None)
        own, by, rest = np.split(found[0], [len(hands), len(hands) * (1 + told.shape[1])])
        by = by.reshape(len(hands), -1)
        return Straight([(by[h], own[h]) for h in hands], (rest, found[1]))
    out = []
    for h in hands:
        here = there[:, h]
        out.append((np.zeros(told.shape[1]), 0.) if not here.any() else None if not smooth[here, h].all() else formula(told[here], slopes[here, h], 1e-5 * (1 + np.abs(slopes[here, h]))))
    left = gives - sum(np.where(there[:, h], read[:, h] * (told @ s[0] + s[1]), 0) for h, s in enumerate(out) if s)
    return Straight(out, formula(np.concatenate([told, where], 1), left, near) if None not in out else None)


class Rules:
    """All simple rules for one program. What the student is shown decides which can be found: the places need "reads", the rest also "options".
    use: [run, step, option] -> is this a lesson? written: [run, step] the right result"""
    def __init__(self, desk, use, read, gives, written, slopes=None):
        q = {k: np.asarray(v) for k, v in desk.few.items()}
        self.desk, seen, L = desk, use.any(0), len(desk.lines)
        self.place, self.straight, self.pick, self.same = {}, {}, np.full(L, NETWORK), np.zeros(L, bool)
        for line in range(L):
            here = q["line"] == line
            t, w = np.nonzero(seen & here[:, None])
            # Step and option change what a formula gives only by the fixed numbers in it, or if another option has another formula
            self.same[line] = len(t) > 0 and np.ptp(desk.numbers[t, w]) == 0 and (np.ptp(q["told"][t, w], 0) <= 1e-6).all()
            for hand in range(desk.hands):
                self._place(q, line, hand, t, w)
            self._straight(q, line, *np.nonzero(use & here[None, :, None]), read, gives, slopes)
            if q["kind"][here][0] < 3:
                self._pick(q, line, here, use, gives, written)
        at = self.plan(desk)["at"]
        for line, hand in list(self.place):  # a place can hold several numbers one after the other. The rule has to find the one that is there now
            here = seen & (q["line"] == line)[:, None]
            if (at[..., hand] != q["reads"][..., hand])[here].any():
                del self.place[line, hand]

    def _times(self, q, t, w): return q["where"][t, w, self.desk.at - 2].astype(int)

    def _place(self, q, line, hand, t, w):
        cell, x, times, number = q["reads"][t, w, hand], q["where"][t, w].astype(float), self._times(q, t, w), self.desk.numbers[t, w]
        table, index = q["table"][cell].argmax(1), q["index"][cell].astype(float)
        for group in GROUPS:
            key, found = group(number, times), {}
            for g in np.unique(key):
                i = key == g
                place = [formula(x[i], index[i, k], 1e-3, whole=True) for k in range(index.shape[1])] if np.ptp(table[i]) == 0 else [None]
                if None in place:
                    break
                found[g] = table[i][0], place
            else:
                if found:
                    self.place[line, hand] = group, found
                return

    def _straight(self, q, line, r, t, w, read, gives, slopes):
        if not len(r):
            return
        there, smooth = q["reads"][t, w] < self.desk.steps.none, self.desk.smooth[q["reads"][t, w]]
        data = read[r, t, w].astype(float), there, gives[r, t, w].astype(float), q["told"][t, w].astype(float), q["where"][t, w].astype(float), None if slopes is None else slopes[r, t, w].astype(float), smooth
        best = None
        for group in OPTIONS:
            key = group(self.desk.numbers[t, w], 0)
            found = {g: straight(*(None if v is None else v[key == g] for v in data)) for g in np.unique(key)}
            score = sum(s.done for s in found.values()) == len(found), min(sum(x is not None for x in s.slopes) for s in found.values())
            if best is None or score > best[0]:
                best = score, group, found
            if score[0]:
                break
        self.straight[line] = best[1:]

    def _pick(self, q, line, here, use, gives, written):
        """The rule whose option has the number that was written. For // and % the number of the option is written, so there the means count."""
        ok, lesson = use[:, here], use[:, here].any(2)
        if not lesson.any():
            return
        means = np.broadcast_to(q["gives"][here], ok.shape) if q["kind"][here][0] == 2 else gives[:, here]
        for rule, size in (SMALLEST, gives[:, here]), (LARGEST, -gives[:, here]), (CLOSEST, np.abs(gives[:, here])):
            got = np.take_along_axis(means, np.where(ok, size, np.inf).argmin(2)[..., None], 2)[..., 0]
            if (np.abs(got - written[:, here]) <= 1e-4 * (1 + np.abs(written[:, here])))[lesson].all():
                self.pick[line] = rule
                return

    def left(self, use):
        """What only a network can do: {line: what}. Empty if a simple rule was found for everything"""
        q, out = {k: np.asarray(v) for k, v in self.desk.few.items()}, {}
        for line, name in enumerate(self.desk.lines):
            here = q["line"] == line
            if not use[:, here].any():
                continue
            missing = ["which number to read"] * any((line, h) not in self.place for h in range(self.desk.hands))
            missing += ["what an option gives"] * (line not in self.straight or not all(s.done for s in self.straight[line][1].values()))
            missing += ["which option counts"] * bool(q["kind"][here][0] < 3 and self.pick[line] == NETWORK)
            if missing:
                out[name] = missing
        return out

    def plan(self, desk):
        """The rules, worked out for every step and option of this program in any size:
        at [step, option, hand] number in memory, -1 if no rule says it. slope, rest: gives = read @ slope + rest, plus the network where net is true, which sees the hands in bent,
        and step and option unless same [line].
        pick [line]. round [step]: the program says that this is a whole number"""
        q, s = {k: np.asarray(v) for k, v in desk.few.items()}, desk.steps
        shape = q["ok"].shape
        at = np.full((*shape, desk.hands), s.none)
        slope, rest, bent, net = np.zeros(at.shape, np.float32), np.zeros(shape, np.float32), np.ones(at.shape, bool), np.ones(shape, bool)
        for line in range(len(desk.lines)):
            t, w = np.nonzero(q["ok"] & (q["line"] == line)[:, None])
            if not len(t):
                continue
            x, times, number = q["where"][t, w].astype(float), self._times(q, t, w), desk.numbers[t, w]
            for hand in range(desk.hands):
                if (line, hand) not in self.place:
                    at[t, w, hand] = -1
                    continue
                group, found = self.place[line, hand]
                key = group(number, times)
                key = np.where(np.isin(key, list(found)), key, max(found))
                for g, (table, place) in found.items():
                    i = np.flatnonzero(key == g)
                    if len(i):
                        at[t[i], w[i], hand] = desk.there(t[i], np.stack([np.full(len(i), table), *(x[i] @ a + b for a, b in place)], 1))
            if line in self.straight:
                group, found = self.straight[line]
                key = group(number, 0)
                key = np.where(np.isin(key, list(found)), key, max(found))
                for g, rule in found.items():
                    i = key == g
                    a, b, c, d = rule.lines(q["told"][t[i], w[i]].astype(float), x[i])
                    slope[t[i], w[i]], rest[t[i], w[i]], bent[t[i], w[i]], net[t[i], w[i]] = a, b, c, d
        return dict(at=at, slope=slope, rest=rest, bent=bent, net=net & q["ok"], pick=self.pick, same=self.same,
                    round=np.array([x.kind != "fits" and all(v.whole for _, v, _ in x.options) for x in s.steps]))
