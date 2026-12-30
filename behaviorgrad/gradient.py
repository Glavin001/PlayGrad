"""The gradient of a program: which way to change the student so that it wins more often, or sooner.

    g = gradient(MakeTool)             for a student that knows nothing yet: every move has the same odds
    g = gradient(MakeTool, taught)     for the student that bg.teach returned, or any function from a state to a list of odds
    g.win_value                        average of 0.97 ** (moves until the win) from the start. Never winning counts 0
    g.at(state)                        for this state: its win value, how often it is visited, and the gradient of every move

The gradient of a move is the win value if this move is made now, minus the win value of the state. The rules run exactly, for every move in every state,
and the win values solve one balance: win value = sum over moves of odds * win value after the move. Nothing is played, guessed or softened.
visits * odds * gradient is the derivative of the win value at the start, with respect to the student's raw output (logit) for that move.
States that look the same to the student get one common gradient, their average by visits: it can only have one set of odds there.
"""
from collections import defaultdict
import math
from typing import NamedTuple

from .program import LOSE, WIN, is_rule, task
from .solve import GAMMA, Solution, TooLarge

SETTLED = 1e-11  # the balance is found when no win value changes by more than this part of itself
SWEEPS = 20_000


def _short(x, sign=""): return f"{x:{sign}.4f}" if abs(x) >= .001 or not x else f"{x:{sign}.1e}"


class Here(NamedTuple):
    """One state."""
    state: object
    win_value: float
    visits: float
    after: dict      # win value after each move
    gradient: dict   # of each move
    odds: dict       # of each move

    def __repr__(self):
        moves = sorted(self.gradient, key=lambda m: -self.gradient[m])
        some, rest = (moves, []) if len(moves) <= 8 else (moves[:5], moves[5:])
        wide = max(len(str(m)) for m in some)
        lines = [f"  {str(m):{wide}}  gradient {_short(self.gradient[m], '+')}  win value after it {_short(self.after[m])}  odds {self.odds[m]:.1%}" for m in some]
        if rest:
            lines.append(f"  {len(rest)} other moves: gradient {_short(self.gradient[rest[0]], '+')} to {_short(self.gradient[rest[-1]], '+')}")
        return "\n".join([f"{self.state}", f"  win value {self.win_value:.4g}, visits {self.visits:.3g}", *lines])


class World:
    """A listed program as numbers: what every move leads to, and which states look the same to the student."""
    kind = "exact"

    def __init__(self, solution):
        sol = solution
        self.solution, self.task, self.states, self.moves = sol, sol.task, sol.states, sol.task.moves
        self.cost = sol.cost
        self.won = [s.stage == WIN for s in sol.states]
        self.over = [s.stage in (WIN, LOSE) for s in sol.states]
        self.begin = [0.] * len(sol.states)
        for s in sol.begin:
            self.begin[sol.index[s.key()]] += 1 / len(sol.begin)
        self.can = [d < math.inf and not o for d, o in zip(sol.far, self.over)]  # a win is possible
        self.looks = [(s.stage, *map(str, self.task.view(s))) for s in sol.states]
        self._views()
        try:
            self._matrix()
        except ImportError:
            self.to = None

    def _views(self):
        """view: a number for each state, the same for states that look the same to the student. first: one state for each view."""
        seen, self.first = {}, []
        self.view = [seen.setdefault(x, len(seen)) for x in self.looks]
        for i, v in enumerate(self.view):
            if v == len(self.first):
                self.first.append(i)

    def _matrix(self):
        import numpy as np
        from scipy.sparse import csr_matrix
        n, m = len(self.states), len(self.moves)
        rows, columns, values = [], [], []
        for i, row in enumerate(self.solution.next):
            for a, to in enumerate(row):
                for p, cost, j in to:
                    rows.append(i * m + a)
                    columns.append(j)
                    values.append(p * GAMMA ** cost)
        self.to = csr_matrix((values, (rows, columns)), (n * m, n))
        self.back = self.to.T.tocsr()
        self.won, self.over, self.can, self.begin, self.view, self.first = map(np.asarray, (self.won, self.over, self.can, self.begin, self.view, self.first))

    @staticmethod
    def join(worlds):
        """Several worlds side by side as one. A start is in each of them with equal chance."""
        import numpy as np
        from scipy.sparse import block_diag
        new = object.__new__(World)
        one = worlds[0]
        new.solution, new.task, new.moves, new.cost = None, one.task, one.moves, sum(w.cost for w in worlds)
        new.states = [s for w in worlds for s in w.states]
        new.won, new.over, new.can = (np.concatenate([getattr(w, k) for w in worlds]) for k in ("won", "over", "can"))
        new.begin = np.concatenate([w.begin for w in worlds]) / len(worlds)
        new.looks = [x for w in worlds for x in w.looks]
        new._views()
        new.view, new.first = np.asarray(new.view), np.asarray(new.first)
        new.to = block_diag([w.to for w in worlds], format="csr")
        new.back = new.to.T.tocsr()
        return new

    def index(self, state): return self.solution.index[state.key()]

    def some(self, ids): return [self.states[i] for i in ids]

    def rows(self, ids):
        """These states as arrays"""
        from .batch import batch
        import numpy as np
        return {k: np.asarray(v) for k, v in batch(self.task).pack(self.some(ids)).items()}

    def solve(self, odds, near=None):
        """(win value of every state, win value after every move, visits) for a student with these odds. near: a win value to start from."""
        if self.to is None:
            return self._solve_plain(odds)
        import numpy as np
        n, m = len(self.states), len(self.moves)
        go = ~self.over
        worth, after = self.won * 1. if near is None else near, None
        for sweep in range(SWEEPS):
            after = (self.to @ worth).reshape(n, m)
            new = np.where(self.over, self.won, (odds * after).sum(1))
            settled = (np.abs(new - worth) <= SETTLED * new).all()
            worth = new
            if settled:
                break
        else:
            raise RuntimeError(f"{self.task.name}: the win values did not settle in {SWEEPS} rounds")
        share, visits = (odds * go[:, None]).reshape(-1), self.begin * 1.
        for sweep in range(SWEEPS):
            new = self.begin + self.back @ (share * np.repeat(visits, m))
            settled = (np.abs(new - visits) <= SETTLED * new).all()
            visits = new
            if settled:
                break
        else:
            raise RuntimeError(f"{self.task.name}: the visits did not settle in {SWEEPS} rounds")
        return worth, after, visits * go

    def _solve_plain(self, odds):
        """The same without NumPy and SciPy, for small programs."""
        ways, n = self.solution.next, len(self.states)
        weigh = [[[(p * GAMMA ** cost, j) for p, cost, j in to] for to in row] for row in ways]
        worth, visits = [float(w) for w in self.won], list(self.begin)
        for _ in range(SWEEPS):
            after = [[sum(w * worth[j] for w, j in to) for to in row] for row in weigh]
            new = [float(w) if o else sum(p * q for p, q in zip(ps, qs)) for w, o, ps, qs in zip(self.won, self.over, odds, after)]
            settled = all(abs(a - b) <= SETTLED * a for a, b in zip(new, worth))
            worth = new
            if settled:
                break
        for _ in range(SWEEPS):
            new = list(self.begin)
            for i in range(n):
                if not self.over[i] and visits[i]:
                    for p, to in zip(odds[i], weigh[i]):
                        for w, j in to:
                            new[j] += visits[i] * p * w
            settled = all(abs(a - b) <= SETTLED * a for a, b in zip(new, visits))
            visits = new
            if settled:
                break
        return worth, after, [0. if o else v for v, o in zip(visits, self.over)]

    def common(self, worth, after, visits):
        """The gradient of every move in every state, the same for states that look the same."""
        if self.to is None:
            groups = defaultdict(list)
            for i, v in enumerate(self.view):
                groups[v].append(i)
            out = [None] * len(self.states)
            for group in groups.values():
                total = sum(visits[i] for i in group)
                share = [visits[i] / total if total else 1 / len(group) for i in group]
                g = [sum(s * (after[i][a] - worth[i]) for s, i in zip(share, group)) for a in range(len(self.moves))]
                for i in group:
                    out[i] = g
            return out
        import numpy as np
        own = np.where(self.over[:, None], 0, after - worth[:, None])
        if len(self.first) == len(self.states):
            return own
        total = np.bincount(self.view, visits)[self.view]
        share = np.where(total > 0, visits / np.where(total > 0, total, 1), 1 / np.bincount(self.view)[self.view])
        return np.stack([np.bincount(self.view, share * own[:, a]) for a in range(own.shape[1])], 1)[self.view]


class Gradient:
    """What bg.gradient returns for a game. states, odds, win_values, visits and gradient have one entry per state."""
    def __init__(self, world, odds):
        self.world, self.task, self.moves, self.kind = world, world.task, world.moves, world.kind
        self.odds = odds
        self.win_values, self.after, self.visits = world.solve(odds)
        self.gradient = world.common(self.win_values, self.after, self.visits)

    @property
    def states(self): return self.world.states

    @property
    def win_value(self): return float(sum(b * v for b, v in zip(self.world.begin, self.win_values)))

    def at(self, state):
        i = self.world.index(state)
        by = lambda row: {m: float(x) for m, x in zip(self.moves, row)}
        return Here(self.world.some([i])[0], float(self.win_values[i]), float(self.visits[i]), by(self.after[i]), by(self.gradient[i]), by(self.odds[i]))

    def __repr__(self):
        starts = [i for i, b in enumerate(self.world.begin) if b]
        most = max(starts, key=lambda i: self.world.begin[i])
        where = "the first state" if len(starts) == 1 else "one of the first states" if self.kind == "exact" else "the grid point next to the start"
        return f"{self.task.name}: {len(self.odds)} states, win value {self.win_value:.4g} ({self.kind}). In {where}:\n{self.at(self.world.some([most])[0])}"


class Pool:
    """A program with a new world every game, such as a new recipe book. Every game is listed from its own start and kept, so it can teach many times."""
    kind = "exact"

    def __init__(self, program, start=None, most=50_000):
        """start(rng): the first state of a new game, if it is not task(program).start"""
        self.task, self.worlds, self.cost, self.skipped, self.most = task(program), [], 0, 0, most
        self.start, self.moves = start or self.task.start, self.task.moves

    def more(self, rng, n):
        """Lists n new games. One with more than `most` states is counted and left out."""
        for _ in range(n):
            try:
                self.worlds.append(World(Solution(self.task, [self.start(rng)], self.most)))
                self.cost += self.worlds[-1].cost
            except TooLarge as e:
                self.skipped, self.cost, why = self.skipped + 1, self.cost + getattr(e, "cost", 0), e
        if not self.worlds:
            raise TooLarge(f"{why}, even from one start")

    def draw(self, rng, n): return World.join(rng.sample(self.worlds, min(n, len(self.worlds))))


def world(program, starts=None, most=200_000, cells=20_000):
    """The program as numbers, or TooLarge with the reason."""
    if isinstance(program, World):
        return program
    if isinstance(program, Solution):
        return World(program)
    t = task(program)
    try:
        return World(Solution(t, starts, most))
    except TooLarge as e:
        if starts is not None or not (t.controls or any(k.values() is None for k in t.fields.values())):
            raise
        from .grid import GridWorld  # this one needs JAX
        try:
            return GridWorld(t, cells)
        except TooLarge as other:
            raise TooLarge(f"{e}, and {other}") from None


def gradient(program, *args, **named):
    """For a game: gradient(program, student=None, starts=None, most=200_000), see the top of this file.
    student: what bg.teach returned, a function from a state to its odds in the order of task(program).moves, or None for equal odds.
    For a bg.rule: gradient(rule, **inputs), how the result changes with every input. See calculation.py."""
    if is_rule(program):
        from .calculation import slopes
        return slopes(program, **named)
    return _of_a_game(program, *args, **named)


def _of_a_game(program, student=None, starts=None, most=200_000):
    try:
        w = world(program, starts, most)
    except TooLarge as e:
        raise TooLarge(f"no gradient: {e}. It needs a list of all states. bg.teach still works, with another guide") from None
    n = len(w.moves)
    if student is None:
        odds = [[1 / n] * n] * len(w.states)
    elif getattr(student, "odds", None):
        odds = student.odds(w.states)
    else:
        odds = [list(student(s)) for s in w.states]
        if (wrong := next((i for i, o in enumerate(odds) if len(o) != n or min(o) < 0 or abs(sum(o) - 1) > 1e-6), None)) is not None:
            raise ValueError(f"in {w.states[wrong]} the student's odds are {odds[wrong]}. They need one number for each of the {n} moves, with sum 1")
    if w.to is not None:
        import numpy as np
        odds = np.asarray(odds, np.float64)
        odds = odds / odds.sum(1, keepdims=True)
    return Gradient(w, odds)


FLOOR = .001


def sized(odds, g, worth):
    """The odds to aim for: a step along the gradient that has the same size in every state, however small the gradient is there.
    Odds below FLOOR count as FLOOR. Otherwise a student that is sure of a wrong move would keep it: 1e-9 times any step is still nothing."""
    try:
        import numpy as np
    except ImportError:
        out = []
        for ps, gs, v in zip(odds, g, worth):
            size = max(map(abs, gs))
            row = [max(p, FLOOR) * math.exp(2 * x / size if size > 1e-9 * v else 0) for p, x in zip(ps, gs)]
            out.append([x / sum(row) for x in row])
        return out
    size = np.abs(g).max(1, keepdims=True)
    there = size > 1e-9 * np.asarray(worth)[:, None]  # below this it is rounding, not a gradient
    target = np.maximum(odds, FLOOR) * np.exp(2 * np.where(there, g / np.where(there, size, 1), 0))
    return target / target.sum(1, keepdims=True)
