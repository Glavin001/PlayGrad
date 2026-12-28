"""Will this program teach? Checked before any training.

It answers with numbers from the program itself: how many decisions carry a signal, how strong it stays far from the win, whether following it wins the real game,
and which parts of the program are broken: goals that cannot be reached, stages that never happen, moves that are never any use, loops that a naive bonus would pay for,
and states that look the same to the student but need different moves.
"""
from collections import defaultdict
import math

from .program import LOSE, WIN, task
from .signals import play
from .solve import Search, Solution, Stages, TooLarge


class Report(dict):
    def __str__(self):
        lines = [self["program"]]
        lines += [f"  {k}: {_text(v)}" for k, v in self.items() if k not in ("program", "problems")]
        lines += [f"  ! {p}" for p in self["problems"]] or ["  no problems found"]
        return "\n".join(lines)


def _text(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, dict):
        return ", ".join(f"{k}: {_text(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return ", ".join(map(_text, v))
    return str(v)


def report(program, starts=None, most=50_000, **options):
    t = task(program)
    out = Report(program=repr(t), problems=[])
    _machine(t, out)
    if t.controls:
        return _continuous(t, out, **options)
    try:
        return _countable(t, Solution(t, starts, most), out)
    except TooLarge as e:
        out["signal"] = f"estimated by looking ahead from each state ({e})"
        look = Search(t, **options)
        s = t.start()
        out["steps to win"] = look.steps(s)
        if out["steps to win"] == math.inf:
            out["problems"].append("no win found from the start")
        return out


def _machine(t, out):
    bad = out["problems"]
    reached, edge = {t.stages[0]}, [t.stages[0]]
    while edge:
        new = {to for s in edge for to in t.graph.get(s, ())} - reached
        reached |= new
        edge = list(new)
    if WIN not in reached:
        bad.append("no stage ever returns bg.WIN" if len(t.stages) > 1 or t.graph[t.stages[0]] else "there is no goal: add goal(s), or a bg.Machine")
    for s in t.stages:
        if s not in reached:
            bad.append(f"no stage leads to {s!r}")
        elif s not in t.hops:
            bad.append(f"{s!r} can never lead to a win")
    loops = sorted({tuple(sorted((a, b))) for a in t.stages for b in t.graph[a] if a in t.graph.get(b, ())})
    if loops:
        out["stages that can go back"] = [" <> ".join(l) for l in loops]


def _countable(t, sol, out):
    """Everything here is exact."""
    bad, steps, table = out["problems"], sol.far, sol.table()
    playing = [i for i, s in enumerate(sol.states) if s.stage not in (WIN, LOSE)]
    winnable = [i for i in playing if steps[i] < math.inf]
    begin = [sol.index[s.key()] for s in sol.begin]
    out["states"] = len(sol.states)
    out["steps to win from the start"] = _range([steps[i] for i in begin])
    if lost := sum(steps[i] == math.inf for i in begin):
        bad.append(f"{lost} of {len(begin)} starts cannot be won")
    if not winnable:
        return out
    dead = len(playing) - len(winnable)
    out["dead ends"] = f"{dead} of {len(playing)} states"
    matter = [i for i in winnable if max(table[i]) - min(table[i]) > 1e-6]
    out["decisions that matter"] = f"{len(matter)} of {len(winnable)} winnable states"

    # Signal strength by distance from the win: the real gradient of winning, against the judgement of every option
    limit = t.limit or int(2 * max(steps[i] for i in begin if steps[i] < math.inf)) + 1 if any(steps[i] < math.inf for i in begin) else 1
    if len(sol.states) * limit <= 2e6:
        wins, slope = _success(sol, begin, limit)
        out["wins by random play"] = wins
        near = defaultdict(list)
        for i in matter:
            good = [a <= min(table[i]) + 1e-6 for a in table[i]]
            p, n = 1 / len(good), sum(good)
            told = math.sqrt(sum(((1 / n if g else 0) - p) ** 2 for g in good))
            near[int(steps[i])].append((slope[i], told))
        half = lambda x: sorted(x)[len(x) // 2]
        out.strength = {d: (half([a for a, _ in v]), half([b for _, b in v])) for d, v in near.items()}  # for bg.draw
        marks = sorted(near)
        marks = sorted({marks[0], marks[len(marks) // 2], marks[-1]})
        out["signal per decision, by steps to win"] = {str(d): f"reward only {max(a for a, _ in near[d]):.1e}, every option {sorted(b for _, b in near[d])[len(near[d]) // 2]:.2f}" for d in marks}
        policy = {i: [float(a <= min(table[i]) + 1e-6) for a in table[i]] for i in winnable}
        policy = {i: [x / sum(p) for x in p] for i, p in policy.items()}
        out["wins by following the signal"] = _success(sol, begin, limit, policy)[0]
    ahead = [t.ahead(s) for s in sol.states]
    lucky = {}
    for i in winnable:
        a = [sol.mean(to, ahead) for to in sol.next[i]]
        good = [x <= min(a) + 1e-9 for x in a]
        lucky[i] = [g / sum(good) for g in good]
    if len(sol.states) * limit <= 2e6:
        out["wins by following the stages alone"] = _success(sol, begin, limit, lucky)[0]

    used = {m for i in winnable for m, a in enumerate(table[i]) if a <= min(table[i]) + 1e-6 and sol.open[i][m]}
    ever = {m for i in playing for m in range(len(t.moves)) if sol.open[i][m]}
    for m, move in enumerate(t.moves):
        if m not in ever:
            bad.append(f"{move} is never allowed")
        elif m not in used:
            out.setdefault("moves that never help", []).append(str(move))
    stages = {s.stage for s in sol.states}
    for s in t.stages:
        if s not in stages:
            bad.append(f"stage {s!r} is never reached")

    # What the student cannot see
    alike = defaultdict(list)
    for i in matter:
        s = sol.states[i]
        alike[(s.stage, *map(str, t.view(s)))].append(i)
    torn = []
    for group in alike.values():
        common = set(range(len(t.moves)))
        for i in group:
            common &= {m for m, a in enumerate(table[i]) if a <= min(table[i]) + 1e-6}
        if not common:
            torn.append(group)
    if torn:
        a, b = _clash(sol, table, torn[0])
        bad.append(f"{len(torn)} views hide something that matters. {a} and {b} look the same but need {_text(sol.best(a))} and {_text(sol.best(b))}")
    return out


def _clash(sol, table, group):
    best = lambda i: {m for m, a in enumerate(table[i]) if a <= min(table[i]) + 1e-6}
    a, b = next(((a, b) for a in group for b in group if not best(a) & best(b)), (group[0], group[-1]))
    return sol.states[a], sol.states[b]


def _success(sol, begin, limit, policy=None):
    """Exact chance to win within the limit, and how strongly each state's odds move it: the size of its gradient."""
    n, m = len(sol.states), len(sol.task.moves)
    even = [1 / m] * m
    policy = policy or {}
    ways = sol.next
    value = [[float(s.stage == WIN) for s in sol.states]]
    options = []
    for _ in range(limit):
        last = value[-1]
        q = [[sum(p * last[j] for p, _, j in to) for to in row] for row in ways]
        value.append([sum(p * x for p, x in zip(policy.get(i, even), q[i])) for i in range(n)])
        options.append(q)
    here = [0.] * n
    for i in begin:
        here[i] += 1 / len(begin)
    grad = [[0.] * m for _ in range(n)]
    for left in range(limit, 0, -1):
        after, q, v = [0.] * n, options[left - 1], value[left]
        for i, w in enumerate(here):
            if w and sol.states[i].stage not in (WIN, LOSE):
                for a, p in enumerate(policy.get(i, even)):
                    grad[i][a] += w * p * (q[i][a] - v[i])
                    for c, _, j in ways[i][a]:
                        after[j] += w * p * c
        here = after
    return sum(value[-1][i] for i in begin) / len(begin), [math.sqrt(sum(x * x for x in g)) for g in grad]


def _range(values):
    low, high = min(values), max(values)
    return low if low == high else f"{_text(float(low))} to {_text(float(high))}"


def _continuous(t, out, cells=20_000):
    s, alone = t.start(), Stages(t)
    moves = t.settings()
    follow = lambda teacher: play(t, lambda s: min(moves, key=lambda m: teacher.after(s, m)), s, limit=t.limit or 200)
    states, _ = follow(alone)
    straight = states[-1].stage == WIN
    out["following the plain slope"] = f"wins in {len(states) - 1} steps" if straight else f"stops in {states[-1]}"
    try:
        from .grid import Grid
        from .tries import Tries
    except ImportError:
        out["signal"] = "install JAX to look ahead"
        return out
    ahead = None
    try:
        g = Grid(t, cells)
        out["steps to win from the start"] = g.steps(s)
        states, _ = follow(g)
        ahead = len(states) - 1 if states[-1].stage == WIN else None
        out["looking ahead on a grid"] = f"wins in {ahead} steps" if ahead else f"stops in {states[-1]}"
        out["signal"] = f"every option judged on a grid of {' x '.join(map(str, g.shape))}"
        if not ahead:
            out["problems"].append("the grid finds no win from the start. Use more cells, or add stages")
    except TooLarge as e:
        try:
            k = Tries(t)
            way = k.way(s)
            ahead = len(way) if way else None
            out["trying out plans"] = f"wins in {ahead} steps" if ahead else "finds no win from the start"
            out["signal"] = f"{'the coach' if t.coach else 'every option judged by trying out plans'} ({e})"
        except TooLarge as why:
            out["signal"] = f"{'the coach' if t.coach else 'the plain slope, through time'} ({why})"
        if not ahead and not straight and not t.coach:
            out["problems"].append("neither the plain slope nor looking ahead wins from the start. A stage or a coach is likely missing")
    if ahead and not straight:
        out["the plain slope misleads"] = "it is defined everywhere and still never wins from the start. bg.teach looks ahead instead"
    return out
