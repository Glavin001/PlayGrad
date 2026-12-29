"""How far every state is from winning, if the rest is played well.

    solve(program)            every reachable state, worked backwards from the wins. Exact.
    Search(program)           looks ahead from one state at a time, for worlds too large to list.
    Coach(program)            follows the author's coach(s) after each option. A bound: the coach may not be the best player.
    Stages(program)           only the reward machine: stages left plus the distance through the current one. Knows nothing about detours.
    teacher(program)          the best of these that works for the program.

All answer `steps(state)`, `after(state, move)` (steps to win when this move comes first) and `kind`.
With dice, steps means the number of certain steps that would be worth as much: a win counts GAMMA per step of delay. Dead ends are at infinity.
"""
from collections import defaultdict
import heapq
import itertools
import math

from .program import LOSE, WIN, task

GAMMA = .97
UNKNOWN = 1000.  # no win found, and not known to be lost either


class TooLarge(Exception):
    pass


def _worth(steps): return 0. if steps == math.inf else GAMMA ** steps
def _steps(worth): return math.inf if worth <= 1e-12 else max(0., math.log(worth) / math.log(GAMMA))


class Teacher:
    kind = "exact"
    complete = True  # looks at every way to win, not only at some known ones

    def __init__(self, program):
        self.task, self.cost = task(program), 0  # cost: simulated moves
        self.asked, self.judged = {}, {}  # steps to win by state, and after every option by state

    def after(self, state, move):
        """Steps to win if this move is made now, this one included."""
        _, ways = self.task.outcomes(state, move)
        self.cost += len(ways)
        if len(ways) == 1:
            return ways[0][1] + self.steps(ways[0][2])
        return _steps(sum(p * _worth(cost + self.steps(s)) for p, cost, s in ways))

    def options(self, state):
        return [self.after(state, m) for m in self.task.moves]

    def best(self, state):
        """The moves that keep the best outcome. Empty if nothing wins."""
        after = self.options(state)
        top = min(after)
        return [] if top == math.inf else [m for m, a in zip(self.task.moves, after) if a <= top + 1e-6]

    def way(self, state, most=1000):
        """A best line of play from here (the luckiest one if there are dice)."""
        line = []
        while state.stage not in (WIN, LOSE) and len(line) < most:
            good = self.best(state)
            if not good:
                return None
            line.append(good[0])
            state = min((s for _, _, s in self.task.outcomes(state, good[0])[1]), key=self.steps)
        return line


class Solution(Teacher):
    """Lists every reachable state, then works backwards. `next[i][m]` holds (chance, cost, state) for everything that move m can lead to in state i."""
    def __init__(self, program, starts=None, most=200_000):
        super().__init__(program)
        t = self.task
        if t.controls:
            raise TooLarge(f"{t.name} has continuous controls")
        self.begin = t.starts() if starts is None else list(starts)
        if self.begin is None:
            raise TooLarge(f"{t.name} can start in too many ways to list. Pass starts=[...]")
        self.states, self.index, self.next, self.open = [], {}, [], []
        for s in self.begin:
            self._add(s)
        i = 0
        while i < len(self.states):
            s, row, allowed = self.states[i], [], []
            if s.stage in (WIN, LOSE):
                row, allowed = [((1, 0, i),)] * len(t.moves), [True] * len(t.moves)
            else:
                for m in t.moves:
                    ok, ways = t.outcomes(s, m)
                    self.cost += len(ways)
                    row.append(tuple((p, cost, self._add(n)) for p, cost, n in ways))
                    allowed.append(ok)
                if len(self.states) > most:
                    error = TooLarge(f"{t.name} has more than {most} states")
                    error.cost = self.cost
                    raise error
            self.next.append(row)
            self.open.append(allowed)
            i += 1
        self.lucky = any(len(to) > 1 for row in self.next for to in row)
        self._backwards()

    def _add(self, state):
        key = state.key()
        if key not in self.index:
            self.index[key] = len(self.states)
            self.states.append(state)
        return self.index[key]

    def _backwards(self):
        before = [[] for _ in self.states]
        for i, row in enumerate(self.next):
            for to in row:
                for _, cost, j in to:
                    before[j].append((cost, i))
        far = [math.inf] * len(self.states)
        order = [(0, i) for i, s in enumerate(self.states) if s.stage == WIN]
        reached = []
        while order:  # cheapest first, so the first time a state is taken is final
            d, i = heapq.heappop(order)
            if far[i] < math.inf:
                continue
            far[i] = d
            reached.append(i)
            for cost, j in before[i]:
                if far[j] == math.inf:
                    heapq.heappush(order, (d + cost, j))
        if self.lucky:  # the distances so far assume good luck. Average over the dice until nothing changes
            worth = [float(s.stage == WIN) for s in self.states]
            for _ in range(10_000):
                moved = 0.
                for i in reached:
                    if self.states[i].stage != WIN:
                        new = max(sum(p * GAMMA ** cost * worth[j] for p, cost, j in to) for to in self.next[i])
                        moved, worth[i] = max(moved, abs(new - worth[i])), new
                if moved < 1e-13:
                    break
            far = [_steps(w) for w in worth]
        self.far = far

    @staticmethod
    def mean(to, values):
        return sum(p * values[j] for p, _, j in to)

    def steps(self, state):
        return self.far[self.index[state.key()]]

    def after(self, state, move):
        return self._after(self.next[self.index[state.key()]][self.task.moves.index(move)])

    def _after(self, to):
        if len(to) == 1:
            return to[0][1] + self.far[to[0][2]]
        return _steps(sum(p * _worth(cost + self.far[j]) for p, cost, j in to))

    def table(self):
        """Steps to win after every option in every state."""
        return [[self._after(to) for to in row] for row in self.next]

    def torn(self):
        """Groups of states that look the same to the student but need different moves. Nobody can play the best move in all of them, so best moves are the wrong thing to teach."""
        if self.task.see is None:  # the student sees everything
            return []
        table, alike = self.table(), defaultdict(list)
        good = {i: {m for m, a in enumerate(row) if a <= min(row) + 1e-6} for i, (s, row) in enumerate(zip(self.states, table)) if s.stage not in (WIN, LOSE) and min(row) < math.inf}
        for i, best in good.items():
            if len(best) < len(table[i]):
                s = self.states[i]
                alike[(s.stage, *map(str, self.task.view(s)))].append(i)
        return [group for group in alike.values() if not set.intersection(*(good[i] for i in group))]


class Search(Teacher):
    """Looks ahead from each state it is asked about. The nearest win is exact if it was found by looking at everything closer.
    Beyond `nodes` states it follows the reward machine's distances instead, and the result is only an upper bound, or UNKNOWN."""
    def __init__(self, program, nodes=20_000):
        super().__init__(program)
        if self.task.controls:
            raise TooLarge(f"{self.task.name} has continuous controls")
        self.nodes, self.known = nodes, {}

    def _ways(self, state):
        for m in self.task.moves:
            _, ways = self.task.outcomes(state, m)
            self.cost += len(ways)
            if len(ways) > 1:
                self.kind = "estimated"  # assumes good luck
            yield from ((cost, s) for _, cost, s in ways)

    def steps(self, state):
        key = state.key()
        if key not in self.known:
            self.known[key] = self._look(state, self.nodes, lambda s: 0)
            if self.known[key] is None:  # too many states: head for the next stage instead of looking everywhere
                self.kind = "estimated"
                found = self._look(state, 2 * self.nodes, self.task.ahead)
                self.known[key] = UNKNOWN if found is None else found
        return self.known[key]

    def _look(self, state, nodes, pull):
        """Cheapest win, taking states in order of cost, or of `pull` if it is not 0. None if there was no room to finish."""
        far, came, done, tie = {state.key(): 0}, {state.key(): None}, set(), itertools.count()
        order = [(pull(state), 0, next(tie), state)]
        while order:
            _, d, _, s = heapq.heappop(order)
            k = s.key()
            if k in done:
                continue
            done.add(k)
            if s.stage == WIN:
                while k is not None:  # everything on the way is now known too
                    self.known[k] = min(d - far[k], self.known.get(k, math.inf)) if k in far else math.inf
                    k = came[k]
                return d
            if s.stage == LOSE:
                continue
            if len(far) > nodes:
                return None
            for cost, n in self._ways(s):
                j = n.key()
                if d + cost < far.get(j, math.inf):
                    far[j], came[j] = d + cost, k
                    heapq.heappush(order, (pull(n) or d + cost, d + cost, next(tie), n))
        self.known |= dict.fromkeys(done, math.inf)  # everything was seen and nothing wins
        return math.inf


class Coach(Teacher):
    """What each option leads to if a known way of playing goes on from there: the author's coach, and any other function from a state to a move.
    With several ways each option is judged by the one that wins soonest, so no single one is the model to copy."""
    kind, complete = "estimated", False

    def __init__(self, program, *ways, most=1000):
        super().__init__(program)
        self.ways = [w for w in (self.task.coach, *ways) if w]
        if not self.ways:
            raise TooLarge(f"{self.task.name} has no coach")
        self.most = self.task.limit or most

    def move(self, state, way=None):
        return self.task.as_move((way or self.ways[0])(state))

    def steps(self, state): return min(self._along(i, state) for i in range(len(self.ways)))

    def _along(self, i, state):
        line, asked = [], self.asked.setdefault(i, {})
        while state.stage not in (WIN, LOSE) and len(line) < self.most:
            if state.key() in asked:
                break
            _, ways = self.task.outcomes(state, self.move(state, self.ways[i]))
            if len(ways) > 1:
                raise TooLarge(f"{self.task.name} uses bg.chance, so one game with the coach does not tell its value")
            line.append((state.key(), ways[0][1]))
            state = ways[0][2]
            self.cost += 1
        far = 0 if state.stage == WIN else asked.get(state.key(), math.inf)
        for k, cost in reversed(line):
            far += cost
            asked[k] = far
        return far


class Stages(Teacher):
    """The reward machine alone, in stages instead of steps."""
    kind = "surrogate"
    def steps(self, state): return self.task.ahead(state)
    def after(self, state, move):
        _, ways = self.task.outcomes(state, move)
        self.cost += len(ways)
        return sum(p * self.steps(s) for p, _, s in ways)


def solve(program, starts=None, most=200_000):
    return Solution(program, starts, most)


def teacher(program, starts=None, most=200_000):
    """The strongest teacher that works here."""
    t = task(program)
    try:
        return Solution(t, starts, most)
    except TooLarge:
        pass
    if t.coach:
        return Coach(t)
    return Stages(t) if t.controls else Search(t)
