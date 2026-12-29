"""Look at the signals of a program: one page that needs nothing else, for a browser.

    bg.draw(RunUp, "cart.html")                     continuous control: students released on the landscape of three signals, and flat maps of the same
    bg.draw(MakeTool, "tool.html")                  a game: every way to win, and how many students take it. Every option judged at every moment
    bg.draw(batch_time, "times.html", rate=1.5)     a rule: the result as a surface, coloured by what decides it. Its slope along every input, with kinks and jumps
"""
from collections import Counter
import json
import math
from pathlib import Path
import random
from typing import NamedTuple

from .number import plain
from .program import LOSE, WIN, Choice, Flag, Many, Real, task
from .freedom import lines
from .report import report
from .rivals import slope, trace
from .signals import play, review
from .solve import GAMMA, Solution
from .solve import teacher as best_teacher


def draw(program, file=None, start=None, moves=None, **at):
    """Write the page and return its path. For a rule, `at` fixes inputs and hidden choices. For a game, `moves` shows a given game instead of a perfect one."""
    if hasattr(program, "kinds"):
        name, parts = program.__name__, _rule(program, at)
    else:
        t = task(program)
        name, parts = t.name, _control(t, start or t.start()) if t.controls else _game(t, start or t.start(), moves)
    page = Path(__file__).with_name("draw.html").read_text()
    data = json.dumps(dict(name=name, parts=parts), default=float).replace("<", "\\u003c")
    file = Path(file or f"{name}.html")
    file.write_text(page.replace("NAME", name).replace("DATA", data))
    return file


def _finite(x): return None if x is None or not math.isfinite(x) else round(float(x), 6)


# Rules

def _rule(f, at, points=60):
    base = {}
    for k, kind in f.kinds.items():
        base[k] = at.pop(k) if k in at else kind.values()[0] if isinstance(kind, Choice) else kind.draw(random.Random(1)) if isinstance(kind, Many) else (kind.low + kind.high) / 2
    if at:
        raise TypeError(f"{f.__name__} has no input {', '.join(at)}")
    parts, places = [], []
    for k in f.seen:
        kind = f.kinds[k]
        for i in range(len(base[k])) if isinstance(kind, Many) else (None,):
            one = kind.kind if isinstance(kind, Many) else kind
            if isinstance(one, (Choice, Flag)) or None in (one.low, one.high):
                continue
            along = k if i is None else f"{k}[{i}]"
            put = lambda x: base | {k: x if i is None else [*base[k][:i], x, *base[k][i + 1:]]}
            look = lambda x: (float(plain(f(**put(x)))), slope(f, along, **put(x)))
            places.append((along, k, i, float(one.low), float(one.high)))
            whole = [(x, *look(x)) for x in range(one.low, one.high + 1)] if one.whole else []
            if any(s.kind == "none" for *_, s in whole):  # a whole number that runs into `%` or a position: points, and no slope between them
                line, breaks = [dict(x=x, y=_finite(y), slope=None) for x, y, _ in whole], []
            else:
                line, breaks = _line(look, float(one.low), float(one.high), points)
            here = base[k] if i is None else base[k][i]
            for p in line:
                p["limits"] = [f"{which} by {float(lead):.3g}" for which, lead in _limits(f, put(p["x"]))]
            parts.append(dict(type="line", along=along, unit=getattr(one, "unit", None) or "", line=line, breaks=breaks, here=[float(here), look(here)[0]],
                              fixed=", ".join(f"{a} = {_say(b)}" for a, b in base.items() if a != k or i is not None)))
    return ([_surface(f, base, *places[:2])] if len(places) > 1 else []) + parts


def _surface(f, base, a, b, across=49):
    """The result over two inputs. A piece is where the same thing decides, or where the slopes are the same."""
    def put(x, y):
        inputs = {k: list(v) if isinstance(v, list) else v for k, v in base.items()}
        for (_, k, i, *_), v in ((a, x), (b, y)):
            if i is None:
                inputs[k] = v
            else:
                inputs[k][i] = v
        return inputs
    xs, ys = ([low + (high - low) * i / (across - 1) for i in range(across)] for *_, low, high in (a, b))
    values, who, slopes = [], [], []
    for y in ys:
        for x in xs:
            seen, sides = trace(f, **put(x, y)), [slope(f, q[0], **put(x, y)).right for q in (a, b)]
            values.append(_finite(seen.value))
            who.append(" and ".join(which for which, *_ in _limits(f, put(x, y))))
            slopes.append(tuple(None if s is None else round(float(s), 3) for s in sides))
    names = [f"{w} decides" for w in who] if any(who) else [f"slope {_say(p)} and {_say(q)}" if None not in (p, q) else "" for p, q in slopes]
    common = [n for n, c in Counter(names).most_common(3) if c > .02 * len(names)]  # a sliver on the edge is no piece
    return dict(type="surface", x=[a[0], xs[0], xs[-1]], y=[b[0], ys[0], ys[-1]], across=across, values=values, slopes=slopes,
                pieces=[common.index(n) if n in common else -1 for n in names] if len(set(names)) <= 6 else None, names=common,
                fixed=", ".join(f"{k} = {_say(v)}" for k, v in base.items() if k not in (a[1], b[1]) or a[2] is not None))


def _say(v): return f"{v:.4g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def _limits(f, inputs):
    out = []
    for limit in trace(f, **inputs).limits:
        which, lead = limit[-2:]
        if lead is not None:
            out.append((which, plain(lead)))
    return out


class _At(NamedTuple):
    """One place on the line, seen from both sides."""
    x: float
    left: tuple    # result and slope just before it
    right: tuple   # and just after it
    broken: bool


def _line(look, low, high, points):
    """Points along one input. Where the slope or the result breaks, both sides are kept. A break between two points is searched for."""
    hair = (high - low) * 1e-7

    def at(x):
        y, s = look(x)
        if s.kind == "smooth":
            return _At(x, (y, s.left), (y, s.right), False)
        sides = [look(min(max(x + d, low), high)) for d in (-hair, hair)]
        return _At(x, (sides[0][0], sides[0][1].right), (sides[1][0], sides[1][1].left), True)

    def surprise(a, b):
        """How much more the result and the slope change than a straight line from a would"""
        return abs(b.left[1] - a.right[1]) * (high - low) + abs(b.left[0] - a.right[0] - (b.x - a.x) * (a.right[1] + b.left[1]) / 2)

    seen, line, breaks = [at(low + (high - low) * i / points) for i in range(points + 1)], [], []
    for i, b in enumerate(seen):
        if i:
            p, q = seen[i - 1], b
            for _ in range(40):
                if surprise(p, q) < 1e-7 or q.x - p.x < hair:
                    break
                m = at((p.x + q.x) / 2)
                if m.broken:
                    p = q = m
                    break
                p, q = (p, m) if surprise(p, m) > surprise(m, q) else (m, q)
            if p is q:
                line, breaks = line + [(m.x, *m.left), (m.x, *m.right)], breaks + [m]
            elif surprise(p, q) > 1e-4:
                m = _At(q.x, p.right, q.left, True)
                line, breaks = line + [(m.x, *m.left), (m.x, *m.right)], breaks + [m]
            line.append((b.x, *b.left))
        if b.broken or not i:
            line.append((b.x, *b.right))
        if b.broken and 0 < i < points:
            breaks.append(b)
    return [dict(x=_finite(x), y=_finite(y), slope=_finite(s)) for x, y, s in line], [
        dict(x=_finite(m.x), y=[_finite(m.left[0]), _finite(m.right[0])], slopes=[_finite(m.left[1]), _finite(m.right[1])],
             kind="jump" if abs(m.right[0] - m.left[0]) > 1e-5 * max(1, abs(m.left[0])) else "kink") for m in breaks]


# Games

def _game(t, s, moves):
    judge = best_teacher(t, [s])
    options = t.settings()
    if moves is None:
        moves = play(t, lambda s: min(options, key=lambda m: judge.after(s, m)), start=s)[1]
    r = review(t, moves, s, judge, random.Random(0))  # the same dice as in play
    names = [str(o.move) for o in r.judged[0].options]
    cells = [[dict(steps=_finite(o.steps), costs=_finite(o.regret), best=o.best, allowed=o.allowed, missing="; ".join(map(str, o.missing))) for o in j.options] for j in r.judged]
    parts = [dict(type="cells", rows=names, cells=cells, kind=judge.kind, won=r.won, steps=[_finite(j.steps) for j in r.judged], stages=[s.stage for s in r.states[:-1]],
                  states=[", ".join(f"{k}={_say(v)}" for k, v in s.dict().items() if k != "stage") for s in r.states[:-1]], played=[names.index(str(m)) for m in r.moves], end=r.states[-1].stage)]
    if isinstance(judge, Solution) and len(judge.states) <= 400:
        parts.insert(0, _river(t, judge))
    if strength := getattr(report(t, [s]), "strength", None):
        parts.append(dict(type="strength", rows=[[d, _finite(a), _finite(b)] for d, (a, b) in sorted(strength.items())]))
    return parts


def _river(t, sol):
    """Every state and every move. From left to right: fewer steps to win. Students are sent through it in the page."""
    after = [[sol._after(to) for to in options] for options in sol.next]
    column = [round(f) if f < math.inf else None for f in sol.far]
    most = max(c for c in column if c is not None)
    begin = [sol.index[s.key()] for s in sol.begin]
    came = [set() for _ in sol.states]
    for i, options in enumerate(sol.next):
        for to in options:
            for _, _, j in to:
                came[j] |= {i} - {j}
    at = [float(i) for i in range(len(sol.states))]  # up and down: near the neighbours, one place each
    place = lambda i: most - column[i] if column[i] is not None else most + 1
    columns = {}
    for i in range(len(sol.states)):
        columns.setdefault(place(i), []).append(i)
    goes = [{j for to in options for _, _, j in to if j != i and column[j] is not None} for i, options in enumerate(sol.next)]
    for sweep in range(24):
        near = came if sweep % 2 else goes
        for c in sorted(columns, reverse=not sweep % 2):
            row = sorted(columns[c], key=lambda i: (sum(at[j] for j in near[i]) / len(near[i]) if near[i] else at[i], i))
            for n, i in enumerate(row):
                at[i] = (n + .5) / len(row) - .5
    under, edge = {}, [i for i in columns.get(most + 1, []) if any(column[j] is not None for j in came[i])]
    for i in edge:  # a dead end stands below the place where the fatal mistake was made, and what follows from it a little further
        under[i] = max(place(j) for j in came[i] if column[j] is not None) + 1
    while edge:
        edge = list({j: None for i in edge for to in sol.next[i] for _, _, j in to if j not in under})
        under |= {j: min(under[i] for i in came[j] if i in under) + .5 for j in edge}
    crowd, nodes = Counter(under.values()), []
    done = Counter()
    for i, s in enumerate(sol.states):
        if i in under:
            x = under[i] + ((done[under[i]] + .5) / crowd[under[i]] - .5) * .4
            done[under[i]] += 1
        else:
            x = place(i)
        nodes.append(dict(x=round(x, 3), y=round(at[i] * len(columns[place(i)]), 3), steps=_finite(sol.far[i]), end=s.stage if s.stage in (WIN, LOSE) else None, stage=s.stage,
                          text=", ".join(f"{k}={_say(v)}" for k, v in s.dict().items() if k != "stage"),
                          to=[] if s.stage in (WIN, LOSE) else [[[round(p, 4), j] for p, _, j in to] for to in sol.next[i]],
                          costs=[_finite(a - min(after[i])) if min(after[i]) < math.inf else 0 for a in after[i]] if after[i] else [], open=[bool(o) for o in sol.open[i]] if sol.next[i] else []))
    return dict(type="river", nodes=nodes, begin=begin, moves=[str(m) for m in t.moves], columns=most + 1, ways=lines(sol)[0], limit=t.limit or 3 * most + 3)


# Continuous control

def _control(t, start, across=61):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from .grid import Grid
    grid, b = Grid(t), None
    b = grid.batch
    if len(grid.free) < 2:
        raise TypeError(f"{t.name} needs two continuous quantities to draw a map")
    ax, ay = grid.free[:2]
    xs, ys = (np.linspace(t.fields[k].low, t.fields[k].high, across) for k in (ax, ay))
    control, kind = next((k, v) for k, v in t.controls.items() if isinstance(v, Real))
    which = list(t.controls).index(control)
    force = np.array([float(m.args[which][1]) for m in grid.moves])
    middle, half = (kind.low + kind.high) / 2, (kind.high - kind.low) / 2
    rest = jnp.array([(k.low + k.high) / 2 if isinstance(k, Real) else 0. for k in t.controls.values()], jnp.float32)
    s, path = start, []
    for _ in range(t.limit or 100):
        if s.stage in (WIN, LOSE):
            break
        path.append([float(getattr(s, ax)), float(getattr(s, ay)), s.stage])
        s = t.step(s, grid.moves[int(np.argmax(np.asarray(grid.worths(b.pack([s])))[0]))])
    path.append([float(getattr(s, ax)), float(getattr(s, ay)), s.stage])
    parts = [_land(t, grid, start, (ax, ay))] if len(grid.free) == 2 else []
    for i, stage in enumerate(t.stages):
        one = {k: np.repeat(np.asarray(v), across * across, 0) for k, v in b.pack([start]).items()}
        mesh = np.meshgrid(xs, ys)
        rows = {k: jnp.asarray(v) for k, v in (one | {ax: mesh[0].ravel().astype(np.float32), ay: mesh[1].ravel().astype(np.float32), "stage": np.full(across * across, i, one["stage"].dtype)}).items()}
        worth = np.asarray(grid.worths(rows))
        top = worth.max(1, keepdims=True)
        good = worth >= top * (1 - 1e-4)
        push = np.where(top[:, 0] > 1e-6, ((good * force).sum(1) / good.sum(1) - middle) / half, np.nan)
        steps = np.where(top[:, 0] > 1e-6, np.log(np.maximum(top[:, 0], 1e-9)) / math.log(GAMMA), np.nan)
        def left(u): return b.ahead(b.step(rows, jnp.broadcast_to(rest, (across * across, len(rest))).at[:, which].set(u), None)).sum()
        slope_ = -np.asarray(jax.grad(left)(jnp.full(across * across, middle, jnp.float32)))
        view = dict(type="map", stage=stage, across=across, x=[ax, float(xs[0]), float(xs[-1])], y=[ay, float(ys[0]), float(ys[-1])], control=control,
                    path=[[*p[:2], p[2] == stage] for p in path])
        for show, values in (("steps", steps), ("ahead", push), ("slope", np.sign(slope_) * (abs(slope_) > 1e-6))):
            parts.append(view | dict(show=show, values=[_finite(float(v)) if v is not None else None for v in np.round(values, 3)]))
    return parts


def _land(t, grid, start, axes, across=41, students=80):
    """Three signals as landscapes, and what the same students do on each of them in the real game: always the push that leads furthest down.
    Where the ground is flat they cannot tell one push from another, so they push at random."""
    import jax.numpy as jnp
    import numpy as np
    b, limit, draw_ = grid.batch, t.limit or 100, np.random.default_rng(0)
    pushes = jnp.array([[float(v) for _, v in m.args] for m in grid.moves])
    spans = [(float(t.fields[k].low), float(t.fields[k].high)) for k in axes]
    one = b.pack([start])

    def rows(points, stage):
        n = len(points)
        return {k: jnp.asarray(points[:, axes.index(k)], jnp.float32) if k in axes else jnp.full(n, stage, v.dtype) if k == "stage" else jnp.repeat(jnp.asarray(v), n, 0) for k, v in one.items()}
    steps_of = lambda worth: np.where(worth > 1e-6, np.log(np.maximum(worth, 1e-9)) / math.log(GAMMA), np.inf)

    def after(s):
        """For every push: is it a win, stages and distance left, steps left"""
        ends = [b.step(s, jnp.broadcast_to(p, (len(s["stage"]), len(p))), None) for p in pushes]
        return np.stack([np.asarray(e["stage"]) == b.win for e in ends], 1), np.stack([np.asarray(b.ahead(e)) for e in ends], 1), steps_of(np.asarray(grid.worths(s)))
    mesh = np.stack([m.ravel() for m in np.meshgrid(*(np.linspace(*s, across) for s in spans))], 1)
    ground, top = [], 1.
    for i in range(len(t.stages)):
        s = rows(mesh, i)
        won, _, steps = after(s)
        steps = steps.min(1)
        top = max(top, steps[np.isfinite(steps)].max())
        ground.append(dict(win=np.where(won.any(1), 0., 1.), distance=np.asarray(b.ahead(s)), ahead=steps))
    far = max(g["distance"].max() for g in ground)
    points = np.stack([draw_.uniform(*s, 40 * students) for s in spans], 1)
    fair = np.flatnonzero(steps_of(np.asarray(grid.worths(rows(points, 0)))).min(1) <= limit * .9)[:students - 1]
    points = np.concatenate([[[float(getattr(start, k)) for k in axes]], points[fair]])
    signals = []
    for name in ("win", "distance", "ahead"):
        s, path = rows(points, t.stages.index(start.stage)), []
        for _ in range(limit + 1):
            path.append(np.stack([np.asarray(s[k], float) for k in axes] + [np.asarray(s["stage"], float)], 1))
            won, left, steps = after(s)
            worth = dict(win=-1. * won, distance=left, ahead=np.where(np.isfinite(steps), steps, 1e6))[name]
            good = worth <= worth.min(1, keepdims=True) + 1e-6
            pick = (draw_.random(good.shape) * good).argmax(1)  # any of the equally good ones
            s = b.step(s, pushes[pick], None)
        path = np.stack(path, 1)
        scale = dict(win=1., distance=far, ahead=top)[name]
        signals.append(dict(name=name, ground=[[None if not math.isfinite(v) else round(float(v) / scale, 3) for v in g[name]] for g in ground],
                            paths=np.round(path, 3).tolist(), won=np.where((path[:, :, 2] == b.win).any(1), (path[:, :, 2] == b.win).argmax(1), -1).tolist()))
    return dict(type="land", across=across, x=[axes[0], *spans[0]], y=[axes[1], *spans[1]], stages=t.stages, top=round(float(top)), limit=limit, signals=signals)
