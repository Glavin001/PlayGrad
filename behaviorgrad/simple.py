"""The simplest rule that gets every lesson right, for each part of the student in steps.py. A network is right where it was taught. A simple rule is also right far beyond.

    place      which number does an option need?   a whole-number formula of step and option, such as "row i - 1, column j"
    straight   what does an option give?           The gradient says it: if the slope for a number read is the same in every lesson, or follows from a fixed number
                                                   in the formula, this part is a straight line. It holds for every number, however large.
                                                   A slope may also follow from another number read: in a * b the slope of a is b. Then the two are multiplied.
                                                   What is left over, such as a * b * c, stays with the network, and only that
    pick       which option counts?                the smallest, the largest, or the one closest to 0

Every rule is checked against all lessons. Where none is right, the network does it as before.
Without the gradient the same kinds of formulas are looked for, by fitting all numbers of a line at once: first with one slope for all numbers from the same table,
then with a slope for each, both also with up to PARTS products. That needs more lessons than there are slopes to find.
"""
import itertools

import numpy as np

PARTS = 3      # a formula for a place, or for what the straight parts leave over, has at most so many parts
LESSONS = 4000  # a formula is fitted to at most so many lessons, and then checked with all
SPARE = 3       # a product, or a formula for a few places only, needs at least so many lessons more than it has numbers to find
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


def places(columns, option):
    """Options share a formula if the program was at the same place: columns are parts of the place, such as a and k in w[a][k]. option: also only if they have the same number"""
    def group(o, n, x):
        key = np.zeros(len(x), int)
        for v in [x[:, c] for c in columns] + [o] * option:
            key = key * 100_003 + np.round(v).astype(int)
        return key
    return group


def follows(s, columns, near, most=2):
    """({column: weight}, start) if the slope s is start + weights @ some of these columns, at most two. The columns are added one by one, always the one that explains most. None if there is no such formula"""
    varies, used = np.flatnonzero(np.ptp(columns, 0) > 1e-9), []
    c = columns[:, varies] - columns[:, varies].mean(0)
    left = s - s.mean()
    for _ in range(min(most, len(varies))):
        if len(s) < len(used) + 2 + SPARE:
            return None
        size = (c ** 2).sum(0)
        gain = np.where(size > 1e-9, (left @ c) ** 2 / np.maximum(size, 1e-9), 0)
        if used:
            gain[used] = 0
        used.append(int(gain.argmax()))
        a = np.concatenate([columns[:, varies[used]], np.ones((len(s), 1))], 1)
        w = np.linalg.lstsq(a, s, rcond=None)[0]
        if (np.abs(a @ w - s) <= near).all():
            return dict(zip(varies[used].tolist(), w[:-1].tolist())), w[-1]
        q = np.linalg.qr(a)[0]
        left, c = s - q @ (q.T @ s), columns[:, varies] - q @ (q.T @ columns[:, varies])


def products(x, y, near, read):
    """[(hand, hand)] so that y = x @ weights + start + products of numbers read. Added one by one, always the one that explains most of what is left. None if up to PARTS of them are not enough"""
    a, found = np.concatenate([x, np.ones((len(x), 1))], 1), []
    a = a[:, [i for i in range(a.shape[1]) if i == a.shape[1] - 1 or np.ptp(a[:, i]) > 1e-9]]
    some = slice(max(1000, 4 * a.shape[1]))
    left, right = np.triu_indices(read.shape[1])
    both = read[some][:, left] * read[some][:, right]
    for _ in range(PARTS):
        if len(x) < a.shape[1] + 1 + SPARE:
            return None
        q = np.linalg.qr(a[some])[0]
        c, e = both - q @ (q.T @ both), y[some] - q @ (q.T @ y[some])
        size = (c ** 2).sum(0)
        i = np.where(size > 1e-6 * (1 + (both ** 2).sum(0)), (e @ c) ** 2 / np.maximum(size, 1e-12), 0).argmax()
        found.append((int(left[i]), int(right[i])))
        a = np.concatenate([a, read[:, left[i:i + 1]] * read[:, right[i:i + 1]]], 1)
        if (np.abs(a @ np.linalg.lstsq(a, y, rcond=None)[0] - y) <= near).all():
            return found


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
    """What some options of a line give: read @ slopes + products + rest. slopes: [hand] -> (weights for the fixed numbers, start) or None if the network has to do it.
    rest: (weights for the fixed numbers and for step and option, start) or None. pairs: [(hand, hand, weight)] numbers read that are multiplied with each other"""
    def __init__(self, slopes, rest, pairs=()): self.slopes, self.rest, self.pairs = slopes, rest, list(pairs)

    done = property(lambda self: self.rest is not None and None not in self.slopes)

    def lines(self, told, where):
        """For many options at once: (slope for each hand, what is added, which hands the network reads, whether it is asked at all)"""
        slope = np.stack([told @ s[0] + s[1] if s else np.zeros(len(told)) for s in self.slopes], 1)
        rest = np.concatenate([told, where], 1) @ self.rest[0] + self.rest[1] if self.rest else np.zeros(len(told))
        return slope, rest, np.broadcast_to([s is None for s in self.slopes], slope.shape), np.full(len(told), not self.done)


def _whole(read, gives, told, where, near, kinds):
    """The formula for all numbers of a line at once, without the gradient. The simplest comes first: one slope for all numbers from the same table, then one for each.
    Each is tried with step and option left out, and with up to PARTS products"""
    some = np.random.default_rng(0).permutation(len(read))[:LESSONS]
    H, Z, W = read.shape[1], told.shape[1], where.shape[1]
    near = near / 10  # a small slope must not pass for 0
    alike = [np.flatnonzero(kinds == k) for k in np.unique(kinds)] if kinds is not None else []
    for groups in ([alike] if len(alike) < H and alike else []) + [[np.array([h]) for h in range(H)]]:
        sums = np.stack([read[:, g].sum(1) for g in groups], 1)
        for x in (sums, np.concatenate([sums, told, where], 1)):
            for pairs in ([], None):
                if pairs is None and (pairs := products(x[some], gives[some], near[some], read[some])) is None:
                    continue
                every = np.concatenate([x, *(read[:, [a]] * read[:, [b]] for a, b in pairs)], 1)
                found = fitted(every[some], gives[some], near[some])
                if found is None or (np.abs(every @ found[0] + found[1] - gives) > near).any():
                    continue
                own, rest, by = np.split(np.concatenate([found[0][:x.shape[1]], np.zeros(len(groups) + Z + W - x.shape[1]), found[0][x.shape[1]:]]), [len(groups), len(groups) + Z + W])
                slope = np.zeros(H)
                for g, v in zip(groups, own):
                    slope[g] = v
                return Straight([(np.zeros(Z), v) for v in slope], (rest, found[1]), [(a, b, c) for (a, b), c in zip(pairs, by)])


def straight(read, there, gives, told, where, slopes=None, smooth=None, kinds=None):
    """The straight part of what these options give. read, there, slopes, smooth: [lesson, hand]. slopes None: the student is not shown the gradient. kinds: [hand] the table it reads from"""
    hands, near = range(read.shape[1]), 2e-5 * (1 + np.abs(gives) + np.abs(read).sum(1))
    if slopes is None:
        if found := _whole(read, gives, told, where, near, kinds):
            return found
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
    open_, found = [h for h in hands if out[h] is None and there[:, h].all() and smooth[:, h].all()], {}
    for h in open_:  # does the slope follow from another number read?
        if f := follows(slopes[:, h], np.concatenate([told, read], 1), 1e-5 * (1 + np.abs(slopes[:, h]) + np.abs(read).max(1))):
            by = np.zeros(told.shape[1])
            for c, w in f[0].items():
                if c < len(by):
                    by[c] = w
            found[h] = (by, f[1]), {c - len(by): w for c, w in f[0].items() if c >= len(by)}
    while bad := [h for h, (_, by) in found.items() if any(j != h and (j not in found or abs(found[j][1].get(h, 0) - w) > 1e-3 * (1 + abs(w))) for j, w in by.items())]:
        found = {h: v for h, v in found.items() if h not in bad}  # in a * b each of the two has the other one as its slope
    for h, (s, _) in found.items():
        out[h] = s
    pairs = [(h, j, w if j != h else w / 2) for h, (_, by) in found.items() for j, w in by.items() if j >= h]
    left = gives - sum(np.where(there[:, h], read[:, h] * (told @ s[0] + s[1]), 0) for h, s in enumerate(out) if s) - sum(read[:, a] * read[:, b] * w for a, b, w in pairs)
    return Straight(out, formula(np.concatenate([told, where], 1), left, near) if None not in out else None, pairs)


class Rules:
    """All simple rules for one program. What the student is shown decides which can be found: the places need "reads", the rest also "options".
    use: [run, step, option] -> is this a lesson? written: [run, step] the right result
    blocks=False: does not look for a formula for a bg.outside, so that a network has to learn it"""
    def __init__(self, desk, use, read, gives, written, slopes=None, blocks=True):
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
            if blocks or not any(s.outside for s, yes in zip(desk.steps.steps, here) if yes):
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
        table = np.where(there, q["table"][q["reads"][t, w]].argmax(-1), -1)
        kinds = table.max(0) if (np.where(there, table, table.max(0)) == table.max(0)).all() else None
        data = read[r, t, w].astype(float), there, gives[r, t, w].astype(float), q["told"][t, w].astype(float), q["where"][t, w].astype(float), None if slopes is None else slopes[r, t, w].astype(float), smooth
        best = None
        for group in OPTIONS:
            key = group(self.desk.numbers[t, w], 0)
            found = {g: straight(*(None if v is None else v[key == g] for v in data), kinds) for g in np.unique(key)}
            score = sum(s.done for s in found.values()) == len(found), min(sum(x is not None for x in s.slopes) for s in found.values())
            if best is None or score > best[0]:
                best = score, group, found
            if score[0]:
                break
        else:
            best = self._places(q, t, w, data, kinds) or best
        self.straight[line] = best[1:]

    def _places(self, q, t, w, data, kinds):
        """One formula for each place in the code, such as w[a][k] * x[t, k] with another w for every a and k. Only if it gets every lesson right and none of them has just a few lessons"""
        x, number, tries, seen = q["where"][t, w], self.desk.numbers[t, w], [], set()
        columns = [c for c in range(self.desk.at) if np.ptp(x[:, c]) > 0]
        columns = [c for i, c in enumerate(columns) if not any((x[:, c] == x[:, d]).all() for d in columns[:i])]
        for n in 1, 2:
            for some in itertools.combinations(columns, n):
                for option in (False, True) if np.ptp(number) else (False,):
                    _, key, count = np.unique(group := places(some, option)(number, None, x), return_inverse=True, return_counts=True)
                    if count.min() > SPARE and len(count) > 1:
                        tries.append((len(count), len(tries), places(some, option), group))
        for _, _, group, key in sorted(tries, key=lambda v: v[:2]):
            order = key.argsort(kind="stable")
            found = {}
            for i in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
                s = straight(*(None if v is None else v[i] for v in data), kinds)
                if not s.done:
                    break
                found[int(key[i[0]])] = s
            else:
                return None, group, found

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
        at [step, option, hand] number in memory, -1 if no rule says it. slope, pairs, factor, rest: gives = read @ slope + factor @ (products of the pairs) + rest,
        plus the network where net is true, which sees the hands in bent,
        and step and option unless same [line].
        pick [line]. round [step]: the program says that this is a whole number"""
        q, s = {k: np.asarray(v) for k, v in desk.few.items()}, desk.steps
        shape = q["ok"].shape
        at = np.full((*shape, desk.hands), s.none)
        slope, rest, bent, net = np.zeros(at.shape, np.float32), np.zeros(shape, np.float32), np.ones(at.shape, bool), np.ones(shape, bool)
        most = max((len(s.pairs) for _, found in self.straight.values() for s in found.values()), default=0)
        pairs, factor = np.zeros((*shape, most, 2), np.int32), np.zeros((*shape, most), np.float32)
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
                if group in OPTIONS:
                    key = group(number, 0)
                    key = np.where(np.isin(key, list(found)), key, max(found))
                else:
                    key = group(number, 0, x)
                    if (new := ~np.isin(key, list(found))).any():
                        raise ValueError(f"{s.steps[t[new.argmax()]].text}: the student learned a formula for each place, and this size has places it never saw")
                order = key.argsort(kind="stable")
                for i in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
                    rule = found[key[i[0]]]
                    for n, (one, two, c) in enumerate(rule.pairs):
                        pairs[t[i], w[i], n], factor[t[i], w[i], n] = (one, two), c
                    a, b, c, d = rule.lines(q["told"][t[i], w[i]].astype(float), x[i])
                    slope[t[i], w[i]], rest[t[i], w[i]], bent[t[i], w[i]], net[t[i], w[i]] = a, b, c, d
        return dict(at=at, slope=slope, rest=rest, pairs=pairs, factor=factor, bent=bent, net=net & q["ok"], pick=self.pick, same=self.same,
                    round=np.array([x.kind != "fits" and all(v.whole for _, v, _ in x.options) for x in s.steps]))
