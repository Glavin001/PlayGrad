"""What has to be right, and what is up to the student.

A program shows one way to get an answer. A student may find another: in a different order, in parallel, with other numbers in between.
    laws(rule)                    relations between answers that hold however they are computed, found by trying to break them
    same(rule, name, parts)       which stretches of a row mean the same, so that a student may treat them as one
    meaning(rule)                 which of the author's steps belong to the problem, and which only to the author's method
    accepts(program, solutions)   which signals leave different correct solutions alone, and which would push them towards the author's method
    follows(program, student, ways)   which known way a student has settled into, or whether it found its own
A signal about answers can never reject a correct solution. A signal about steps can. `accepts` checks this on real solutions.
"""
from collections import Counter
from fractions import Fraction
import functools
import math
import random
from typing import NamedTuple

from .check import flat, missing, spread
from .number import Tape, plain
from .program import LOSE, WIN, Choice, Many, Real, task
from .rivals import _same, slope, trace
from .signals import play
from .solve import teacher as best_teacher


class Law(NamedTuple):
    text: str
    holds: bool
    tried: int
    example: tuple   # inputs that show it or, if it does not hold, the pair that breaks it
    pair: object     # rng -> (inputs, other inputs)
    agree: object    # (answer, other answer) -> bool, exact or within a tolerance

    def kept_by(self, solution, tries=200, seed=1, close=1e-6):
        """Share of cases in which any other solution, for example a trained network, respects this law."""
        rng = random.Random(seed)
        cases = [self.pair(rng) for _ in range(tries)]
        return sum(bool(self.agree(solution(**a), solution(**b), close)) for a, b in cases) / tries

    def __str__(self): return f"{self.text} ({'held in' if self.holds else 'broken after'} {self.tried} tries)"


def _near(a, b, close):
    return _same(a, b) if not close else abs(float(a) - float(b)) <= close * max(1, abs(float(a)), abs(float(b)))


def _draw(kind, rng):
    if isinstance(kind, Many):
        return [_draw(kind.kind, rng) for _ in range(kind.n)]
    if isinstance(kind, Real):  # fractions, so that equal means equal
        return Fraction(rng.randint(math.ceil(8 * kind.low), math.floor(8 * kind.high)), 8)
    return kind.draw(rng)


def laws(f, tries=300, seed=0, **hidden):
    """Try a list of possible relations on random inputs. Says how often each was tried: this is evidence, not a proof.
    A law that breaks comes with the pair that breaks it, which is often the best example to teach with."""
    kinds = {k: f.kinds[k] for k in f.seen}
    amounts = [k for k, v in kinds.items() if not isinstance(v.kind if isinstance(v, Many) else v, Choice)]
    rows = [k for k, v in kinds.items() if isinstance(v, Many)]
    draw = lambda rng: {k: _draw(v, rng) for k, v in kinds.items()}
    equal = _near
    found = []

    def attempt(text, change, agree=equal):
        """change(inputs, rng) -> other inputs"""
        def pair(rng):
            x = draw(rng)
            return x, change(x, rng)
        rng = random.Random(seed)
        for i in range(1, tries + 1):
            a, b = pair(rng)
            if not agree(f(**a, **hidden), f(**b, **hidden), 0):
                break
        else:
            found.append(Law(text, True, tries, (a, b), pair, agree))
            return True
        found.append(Law(text, False, i, (a, b), pair, agree))
        return False

    free = [k for k, v in kinds.items() if attempt(f"{k} does not matter", lambda x, rng, k=k: x | {k: _draw(kinds[k], rng)})]
    for i, a in enumerate(kinds):
        for b in list(kinds)[i + 1:]:
            if a not in free and b not in free and repr(kinds[a]) == repr(kinds[b]):
                attempt(f"{a} and {b} can be swapped", lambda x, rng, a=a, b=b: x | {a: x[b], b: x[a]})
    for k in rows:
        if k not in free:
            attempt(f"the order of {k} does not matter", lambda x, rng, k=k: x | {k: rng.sample(x[k], len(x[k]))})
    for k in amounts:
        if k in free:
            continue
        def more(x, rng, k=k):
            by = rng.randint(1, 3) if not isinstance(_kind(kinds[k]), Real) else Fraction(rng.randint(1, 24), 8)
            if k not in rows:
                return x | {k: x[k] + by}
            i = rng.randrange(len(x[k]))
            return x | {k: x[k][:i] + [x[k][i] + by] + x[k][i + 1:]}
        _ = attempt(f"more {k} never lowers the result", more, lambda a, b, close: b >= a - close) or \
            attempt(f"more {k} never raises the result", more, lambda a, b, close: b <= a + close)
    units = {}
    for k in amounts:
        units.setdefault(_kind(kinds[k]).unit, []).append(k)
    for names in units.values():
        names = [k for k in names if k not in free]
        if names:
            times = lambda x, k, by: [v * by for v in x[k]] if k in rows else x[k] * by
            attempt(f"doubling {' and '.join(names)} doubles the result", lambda x, rng, names=names: x | {k: times(x, k, 2) for k in names}, lambda a, b, close: _near(2 * a, b, close))
    return found


def _kind(kind): return kind.kind if isinstance(kind, Many) else kind


def same(f, name, parts, tries=300, longest=4, seed=0, **others):
    """Groups of stretches of a row that no surrounding can tell apart: f(before + a + after) == f(before + b + after) for all that were tried.
    Whatever a student remembers about a stretch, it needs no more than its group. So the groups say what matters without saying how to store it.
    Any two stretches can be joined and the group of the result depends only on their groups, in any grouping: this is what makes parallel solutions possible."""
    rng, kind = random.Random(seed), _kind(f.kinds[name])
    around = [([], [])] + [([_draw(kind, rng) for _ in range(rng.randint(0, longest))], [_draw(kind, rng) for _ in range(rng.randint(0, longest))]) for _ in range(tries)]
    groups = {}
    for part in parts:
        groups.setdefault(tuple(plain(f(**others | {name: [*a, *part, *b]})) for a, b in around), []).append(part)
    return list(groups.values())


class Meaning(NamedTuple):
    facts: list      # steps whose value follows from what a stretch means. Every correct method can answer them, so they are safe to teach
    method: dict     # the other steps, each with two stretches that mean the same but differ in this step. Teaching them prescribes a method
    enough: bool     # the facts tell apart all stretches that have to be told apart: a student that knows them needs nothing else
    stretches: int
    groups: int

    def __str__(self):
        return "\n".join([f"{self.stretches} stretches, {self.groups} meanings", f"facts: {', '.join(self.facts) or 'none'}" + (" (enough to continue from any point)" if self.enough else "")]
                         + [f"only the author's method: {k}. {a} and {b} mean the same, but {k} differs" for k, (a, b) in self.method.items()])


def meaning(f, name=None, tries=300, longest=3, seed=0, **others):
    """Sort the values named with bg.step into facts about the problem and habits of this program.
    Two stretches mean the same if no surrounding can tell them apart. A step that differs between two such stretches is not needed by anyone else.
    Tried on random stretches, so it is evidence, not a proof."""
    rows = [k for k, v in f.kinds.items() if isinstance(v, Many)]
    name = name or (rows[0] if len(rows) == 1 else None)
    if name is None:
        raise TypeError(f"{f.__name__} needs exactly one row (bg.Many), or say which one")
    rng, kind, parts = random.Random(seed), _kind(f.kinds[name]), {}
    for i in range(tries):
        part = [_draw(kind, rng) for _ in range(1 + i % longest)]
        parts[tuple(part)] = part
    groups = same(f, name, list(parts.values()), 100, longest, seed, **others)
    last = lambda part: dict(trace(f, **others | {name: part}).steps)  # the value of every step after this stretch alone
    known, method, names = [], {}, {}  # names in order of appearance
    for g in groups:
        steps = [last(part) for part in g]
        known.append(steps[0])
        names |= {k: None for s in steps for k in s}
        for k in names:
            for part, s in zip(g, steps):
                if k not in method and not _same(s.get(k), steps[0].get(k)):
                    method[k] = (g[0], part)
    facts = [k for k in names if k not in method] if len(groups) < len(parts) else []  # nothing to compare: nothing is known
    enough = bool(facts) and len({tuple(plain(s.get(k)) for k in facts) for s in known}) == len(groups)
    return Meaning(facts, method, enough, len(parts), len(groups))


class Accepted(NamedTuple):
    table: dict    # signal: {solution: True if the signal leaves it alone}
    free: list     # signals that accept every correct solution
    strict: list   # signals that would push some correct solution to change
    wrong: list    # solutions that are not correct

    def __str__(self):
        lines = [f"{signal}: accepts {sum(by.values())} of {len(by)} correct solutions" + (f". Rejects {', '.join(k for k, v in by.items() if not v)}" if not all(by.values()) else "")
                 for signal, by in self.table.items()]
        return "\n".join(lines + [f"not correct: {', '.join(self.wrong)}"] * bool(self.wrong))


def accepts(program, solutions, tries=100, seed=0, **hidden):
    """Give every signal several correct solutions. A signal that would push one of them to change prescribes a method, not a result.
    For a rule a solution is a function of the same inputs. For a game it is a function from a state to a move."""
    check = _accepts_rule if hasattr(program, "kinds") and not isinstance(program, type) else _accepts_game
    table, wrong = check(program, solutions, tries, random.Random(seed), hidden)
    table = {signal: {k: v for k, v in by.items() if k not in wrong} for signal, by in table.items()}
    return Accepted(table, [s for s, by in table.items() if all(by.values())], [s for s, by in table.items() if not all(by.values())], wrong)


def _accepts_rule(f, solutions, tries, rng, hidden):
    cases = [{k: _draw(f.kinds[k], rng) for k in f.seen} for _ in range(tries)]
    numbers = [(k if not isinstance(v, Many) else f"{k}[{i}]") for k, v in f.kinds.items() if k in f.seen and not isinstance(_kind(v), Choice) for i in range(v.n if isinstance(v, Many) else 1)]
    known = [law for law in laws(f, **hidden) if law.holds]
    rows = [k for k in f.seen if isinstance(f.kinds[k], Many)]
    table, wrong = {"answers": {}, "slopes": {}, "laws": {}, "meaning": {}, "steps": {}}, []
    parts = [[_draw(_kind(f.kinds[rows[0]]), rng) for _ in range(1 + i % 3)] for i in range(100)] if rows == f.seen else None
    groups = same(f, rows[0], parts, 100, **hidden) if parts else None
    if not parts:
        del table["meaning"]
    for name, g in solutions.items():
        g = functools.wraps(g)(functools.partial(g))
        g.kinds, g.hidden, g.seen = {k: f.kinds[k] for k in f.seen}, [], f.seen
        table["answers"][name] = all(_same(plain(g(**x)), plain(f(**x, **hidden))) for x in cases)
        if not table["answers"][name]:
            wrong.append(name)
            continue
        table["slopes"][name] = all(_same(tuple(slope(g, k, **x)[1:3]), tuple(slope(f, k, **x, **hidden)[1:3])) for x in cases[:20] for k in numbers)
        table["laws"][name] = all(law.kept_by(g, 50, close=0) == 1 for law in known)
        if parts:
            table["meaning"][name] = same(g, rows[0], parts, 100) == groups
        table["steps"][name] = all(_steps(g, x) == trace(f, **x, **hidden).steps for x in cases)
    return table, wrong


def _steps(g, x):
    with Tape() as tape:
        g(**x)
    return tape.steps


def _accepts_game(program, solutions, tries, rng, hidden):
    """Along the games that each solution plays. `one perfect game` is what copying a single demonstration would ask for."""
    t = task(program)
    starts = [t.start(rng) for _ in range(tries)]
    judge = best_teacher(t, starts)
    limit = t.limit or 1000
    table, wrong = {k: {} for k in ("a win in time", "the best options", "one perfect game")}, []
    for name, choose in solutions.items():
        won = best = shown = True
        for s in starts:
            if judge.steps(s) == math.inf:
                continue
            for _ in range(limit):
                if s.stage in (WIN, LOSE) or judge.steps(s) == math.inf:  # over, or it can no longer be won
                    break
                m, good = t.move(choose(s)), judge.best(s)
                best &= m in good
                shown &= m == (good or [None])[0]
                s = t.step(s, m, rng)
            won &= s.stage == WIN
        if not won:
            wrong.append(name)
        for signal, ok in zip(table, (won, best, shown)):
            table[signal][name] = ok
    return table, wrong


class Follows(NamedTuple):
    right: float   # share of games won, or of answers that are right
    like: dict     # known way: share of games or answers that are right and just like it
    own: float     # share that is right and like no known way

    def __str__(self):
        return f"{self.right:.0%} right. " + ", ".join(f"like {k}: {v:.0%}" for k, v in self.like.items()) + f", its own way: {self.own:.0%}"


def follows(program, choose, ways, tries=100, seed=0, close=.05):
    """Which known way has a student settled into, if any? ways: {name: function}. Being unlike all of them is no fault as long as it is right.
    For a game two ways are alike if they make the same moves from the same start, for a bg.check if every number is within `close` of its range."""
    rng, like, own, right = random.Random(seed), Counter({k: 0 for k in ways}), 0, 0
    for _ in range(tries):
        if hasattr(program, "answer"):
            q = {k: program.kinds[k].draw(rng) for k in program.question}
            a, wide = choose(**q), [kind.high - kind.low for *_, kind in spread(program.kinds, program.answer)]
            if missing(program, **q, **(a if isinstance(a, dict) else {program.answer[0]: a})):
                continue
            same_ = [k for k, way in ways.items() if all(abs(x - y) <= close * w for x, y, w in zip(flat(program, a), flat(program, way(**q)), wide))]
        else:
            t = task(program)
            s, dice = t.start(rng), rng.getrandbits(32)
            games = [play(t, f, start=s, rng=random.Random(dice)) for f in (choose, *ways.values())]
            if games[0][0][-1].stage != WIN:
                continue
            same_ = [k for k, g in zip(ways, games[1:]) if g[1] == games[0][1]]
        right += 1
        own += not same_
        like.update(same_)
    return Follows(right / tries, {k: like[k] / tries for k in ways}, own / tries)


def lines(solution):
    """How many different best games there are from each start, and in how many the first is one. A demonstration shows only one of them."""
    count = {}
    for i in sorted(range(len(solution.states)), key=lambda i: solution.far[i]):
        s = solution.states[i]
        if solution.far[i] < math.inf:
            count[i] = 1 if s.stage == WIN else sum(sum(count[j] for _, _, j in to if j in count) for to in _best(solution, i))
    return [count.get(solution.index[s.key()], 0) for s in solution.begin]


def _best(solution, i):
    after = [solution._after(to) for to in solution.next[i]]
    return [to for to, a in zip(solution.next[i], after) if a <= min(after) + 1e-6]


def either_order(program, state):
    """Pairs of allowed moves that lead to the same state whichever comes first, so they could also be made at once."""
    t, pairs = task(program), []
    moves = [m for m in t.moves if t.outcomes(state, m)[0]]
    for i, a in enumerate(moves):
        for b in moves[i + 1:]:
            ends = []
            for x, y in ((a, b), (b, a)):
                ok1, w1 = t.outcomes(state, x)
                ok2, w2 = t.outcomes(w1[0][2], y)
                ends.append(ok2 and len(w1) == len(w2) == 1 and w2[0][2])
            if ends[0] and ends[0] == ends[1]:
                pairs.append((a, b))
    return pairs
