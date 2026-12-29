"""Will this program teach? Checked before any training.

It answers with numbers from the program itself: the win value of a student that knows nothing, the gradient near the win and far from it, whether the best moves win the real game,
and which parts of the program are broken: goals that cannot be reached, stages that never happen, moves that are never any use, loops that a naive bonus would pay for,
and states that look the same to the student but need different moves.
"""
from collections import defaultdict
import math

from .gradient import Gradient, World, _short, sized
from .program import LOSE, WIN, is_rule, task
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
        return "; ".join(f"{k}: {_text(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)) and not hasattr(v, "_fields"):
        return ", ".join(map(_text, v))
    return str(v)


def report(program, starts=None, most=50_000, **options):
    if is_rule(program):
        return _rule(program)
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

    # The gradient for a student that knows nothing yet: every move has the same odds
    w = World(sol)
    g = Gradient(w, _even(w))
    out["win value of an untrained student"] = _short(g.win_value)
    size = {i: (float(g.visits[i]), float(max(map(abs, g.gradient[i])))) for i in matter}
    by = defaultdict(list)
    for i, (v, x) in size.items():
        by[int(steps[i])].append((v, x, v * x))
    if by:
        marks = sorted(by)
        middle = lambda d, k: _short(sorted(x[k] for x in by[d])[len(by[d]) // 2])
        out["gradient by steps to win, medians"] = {f"{d} steps": f"visits {middle(d, 0)}, largest gradient {middle(d, 1)}, product {middle(d, 2)}" for d in sorted({marks[0], marks[len(marks) // 2], marks[-1]})}
        out["visits x gradient below 0.000001"] = f"{sum(v * x < 1e-6 for v, x in size.values())} of {len(matter)} decisions that matter"

    # The size of the plain gradient of winning within the limit, and of the step to the best moves. For the page of bg.draw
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
        policy = {i: [float(a <= min(table[i]) + 1e-6) for a in table[i]] for i in winnable}
        policy = {i: [x / sum(p) for x in p] for i, p in policy.items()}
        out["wins by best moves"] = _success(sol, begin, limit, policy)[0]
    ahead = [t.ahead(s) for s in sol.states]
    lucky = {}
    for i in winnable:
        a = [sol.mean(to, ahead) for to in sol.next[i]]
        good = [x <= min(a) + 1e-9 for x in a]
        lucky[i] = [g / sum(good) for g in good]
    if len(sol.states) * limit <= 2e6:
        out["wins by following the stages alone"] = _success(sol, begin, limit, lucky)[0]

    idle = []
    used = {m for i in winnable for m, a in enumerate(table[i]) if a <= min(table[i]) + 1e-6 and sol.open[i][m]}
    ever = {m for i in playing for m in range(len(t.moves)) if sol.open[i][m]}
    for m, move in enumerate(t.moves):
        if m not in ever:
            bad.append(f"{move} is never allowed")
        elif m not in used:
            idle.append(str(move))
    stages = {s.stage for s in sol.states}
    for s in t.stages:
        if s not in stages:
            bad.append(f"stage {s!r} is never reached")

    # What the student cannot see
    torn = sol.torn()
    if idle:
        out["moves that never help" + " a player who sees everything" * bool(torn)] = idle
    if torn:
        a, b = _clash(sol, table, torn[0])
        bad.append(f"{len(torn)} views hide something that matters. {a} and {b} look the same but need {_text(sol.best(a))} and {_text(sol.best(b))}")
        if len(sol.states) <= (5000 if w.to is not None else 500) and len(sol.states) * limit <= 2e6:
            out["wins with these views, taught by the gradient"] = _success(sol, begin, limit if t.limit else max(limit, 100), _taught(w))[0]
    return out


def _even(w):
    n = len(w.moves)
    if w.to is None:
        return [[1 / n] * n for _ in w.view]
    import numpy as np
    return np.full((len(w.view), n), 1 / n)


def _taught(w, rounds=200):
    """The best move in every state for a student that learned from the gradient. No network: a table with one row of odds for each view."""
    odds, top = _even(w), (-1., None)
    for _ in range(rounds):
        worth, after, visits = w.solve(odds)
        value = sum(b * v for b, v in zip(w.begin, worth))
        if value > top[0]:
            top = value, odds
        odds = sized(odds, w.common(worth, after, visits), worth)
    first = [max(range(len(o)), key=lambda a: o[a]) for o in top[1]]
    return {i: [float(a == m) for a in range(len(w.moves))] for i, m in enumerate(first)}


def _rule(f, cases=256):
    """How the result of a calculation changes with every input, over random inputs."""
    out = Report(program=f"{f.__name__}: a calculation with inputs {', '.join(f.kinds)}", problems=[])
    try:
        import numpy as np
        from .calculation import LEFT_OUT, compiled
    except ImportError:
        out["gradient"] = "install JAX to calculate it"
        return out
    r = compiled(f)
    try:
        x = r.draw(np.random.default_rng(0), cases)
    except TypeError as e:
        out["problems"].append(f"{e}. Declare one, for example bg.Real(0, 10)")
        return out
    result, slope, known, _ = r.all(x)
    r.agree(x[:64])
    out["result"] = f"{result.min():.3g} to {result.max():.3g} over {cases} random inputs"
    if not r.jumps.all():
        out["change of the result that the gradient leaves out"] = f"{r.left_out:.1%}"
        if r.left_out > LEFT_OUT:
            out["problems"].append("the result jumps against its slope, as a % b does. Added up along a line, the gradient is further from the real change than 0 is. bg.teach learns from results alone here, unless it is told guide='gradient'")
    for i, name in enumerate(r.names):
        s, no = slope[known[:, i], i], np.flatnonzero(~known[:, i])
        words = []
        if len(s):
            words.append(f"{s.min():.3g} to {s.max():.3g}" + f", 0 for {np.mean(s == 0):.0%}" * bool((s == 0).any()))
        if len(no):
            words.append(("none" if len(no) == cases else f"none for {len(no) / cases:.0%}") + f", because of {r.why(name, r.named(x[no[0]]))}")
        out[f"gradient of {name}"] = ". ".join(words)
        if broken := int((~np.isfinite(s)).sum()):
            out["problems"].append(f"the gradient of {name} is broken for {broken} of {cases} inputs. bg.teach leaves them out")
    _steps(f, out)
    return out


def _steps(f, out):
    """What bg.teach(f, guide="steps") would be taught from, and the lines that this student cannot learn"""
    from .steps import Desk, NoDecision, NoSteps, steps_of
    try:
        s = steps_of(f)
        straight = Desk(f).crooked()
    except NoDecision:
        out["steps"] = "none, the whole rule is one formula"
        return
    except (NoSteps, RuntimeError) as e:
        out["problems"].append(f"it cannot be taught step by step. {e}")
        return
    out["steps"] = f"{len(s.steps)} with {sum(len(x.options) for x in s.steps)} options, over {len(s.ways)} ways through the code" if len(s.ways) > 1 else f"{len(s.steps)} with {sum(len(x.options) for x in s.steps)} options"
    for line, a, b in s.torn:
        out["problems"].append(f"{line} cannot be learned in steps: earlier `if`s decide whether it is {a} or {b}. Pick what changes with bg.min, bg.max or bg.where, or write it into a bg.table")
    for line, share, step, option, name in straight:
        if share > .1 and line not in {t[0] for t in s.torn}:
            out["problems"].append(f"{line} cannot be learned in steps: which number it reads follows no straight-line formula of step and option for {share:.0%} of them, for example {name} for {step.cell.name}" + f", option {','.join(map(str, option))}" * bool(option))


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
        from .grid import Grid, GridWorld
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
        w = GridWorld(g)
        out["win value of an untrained student"] = f"{_short(Gradient(w, _even(w)).win_value)} (estimated on the grid)"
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
