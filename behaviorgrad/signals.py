"""Everything a program can tell a student about one moment, about a whole game, and as a reward."""
import heapq
import math
import random
from typing import NamedTuple

from .program import LOSE, WIN, task
from .solve import GAMMA, Teacher, teacher as best_teacher


class Option(NamedTuple):
    """One possible move, judged as if the rest is played well."""
    move: object
    allowed: bool
    missing: list   # what the move still needs
    steps: float    # to win, this move included. inf: the game is lost
    regret: float   # steps this move costs compared with the best one
    best: bool
    after: object


class Signals(NamedTuple):
    state: object
    options: list
    steps: float    # to win with the best move
    ahead: float    # stages left
    exits: dict     # next stage: (distance, what is missing)
    kind: str       # exact, estimated or surrogate

    best = property(lambda self: [o.move for o in self.options if o.best])
    winnable = property(lambda self: self.steps < math.inf)

    def __str__(self):
        lines = [f"{self.state}", f"  {_n(self.steps)} {'stages' if self.kind == 'surrogate' else 'steps'} to win ({self.kind})"]
        for o in self.options:
            mark = "best" if o.best else "loses the game" if o.steps == math.inf and self.winnable else f"costs {_n(o.regret)}" if self.winnable else ""
            lines.append(f"  {str(o.move):24}{_n(o.steps):>7}  {mark}" + ("" if o.allowed else "  not allowed: " + "; ".join(map(str, o.missing))))
        for to, (far, gaps) in self.exits.items():
            if to != self.state.stage:
                lines.append(f"  to {to}: {'; '.join(map(str, gaps)) or 'ready'}")
        return "\n".join(lines)


def _n(x): return "never" if x == math.inf else f"{x:.3g}"


def signals(program, state, teacher=None, moves=None):
    """Judge every option in a state. `moves` can add options, for example a few settings of a continuous control."""
    t = task(program)
    teacher = teacher if isinstance(teacher, Teacher) else best_teacher(t, [state] if t.starts() is None else None)
    moves = list(moves or t.moves or _settings(t, state, teacher))
    after = [teacher.after(state, m) for m in moves]
    top = min(after)
    options = []
    for m, a in zip(moves, after):
        ok, missing = t.allowed(state, m)
        regret = 0. if a == top else a - top
        options.append(Option(m, ok, missing, a, regret, top < math.inf and regret <= 1e-6, t.outcomes(state, m)[1][0][2]))
    return Signals(state, options, top, t.ahead(state), t.exits(state), teacher.kind)


def _settings(t, state, teacher):
    """For continuous controls: all off, each one at its ends, and what the coach would do."""
    name, = t.actions
    middle = {k: min(max(0, v.low), v.high) for k, v in t.controls.items()}
    tries = [middle] + [middle | {k: end} for k, v in t.controls.items() for end in (v.low, v.high)]
    return [t.move(name, **a) for a in tries] + ([teacher.move(state)] if t.coach and hasattr(teacher, "move") else [])


class Mistake(NamedTuple):
    at: int
    move: object
    regret: float
    better: list
    way_back: object  # a best line of play after the mistake, or None if the game is lost


class Review(NamedTuple):
    states: list
    moves: list
    judged: list      # Signals before each move
    rewards: list
    mistakes: list
    won: bool

    fatal = property(lambda self: next((m for m in self.mistakes if m.regret == math.inf), None))


def review(program, moves, start=None, teacher=None, rng=None):
    """Replay a game: every decision judged, the first fatal mistake, the way back from the others, and a reward per move."""
    t = task(program)
    state = start or t.start(rng)
    teacher = teacher or best_teacher(t, [state])
    pay = Reward(t, teacher)
    states, judged, rewards, mistakes, done = [state], [], [], [], []
    for i, m in enumerate(moves):
        m = t.move(*m) if isinstance(m, tuple) and not hasattr(m, "name") else t.move(m)
        if state.stage in (WIN, LOSE):
            break
        now = signals(t, state, teacher, None if m in t.moves else [m, *_settings(t, state, teacher)])
        after = t.step(state, m, rng)
        judged.append(now)
        rewards.append(pay(state, after))
        chosen = next(o for o in now.options if o.move == m)
        if now.winnable and not chosen.best:
            back = teacher.way(after) if t.moves and chosen.steps < math.inf else None
            mistakes.append(Mistake(i, m, chosen.regret, now.best, back))
        done.append(m)
        state = after
        states.append(state)
    return Review(states, done, judged, rewards, mistakes, state.stage == WIN)


class Reward:
    """A reward for any reinforcement learner: GAMMA * potential(after) - potential(before), plus `win` for the win itself.
    The potential runs from 0 (lost, or as far away as it gets) to 1 (won). Over a game its parts cancel, except for the start and the end.
    So it changes how fast a policy is found, not which one is best, and going round in circles never pays. A fixed bonus per stage would pay every time."""
    def __init__(self, program, teacher=None, win=1., scale=None, gamma=GAMMA):
        self.task = task(program)
        self.teacher = teacher or best_teacher(self.task)
        self.win, self.gamma = win, gamma
        finite = [f for f in getattr(self.teacher, "far", []) if f < math.inf]
        self.worst = max(finite, default=1 + len(self.task.stages)) + 1 if finite or self.teacher.kind == "surrogate" else 100.
        self.scale = scale or 1.

    def potential(self, state):
        return self.scale * (1. if state.stage == WIN else 0. if state.stage == LOSE else max(0., 1 - self.teacher.steps(state) / self.worst))

    def __call__(self, before, after):
        return self.gamma * self.potential(after) - self.potential(before) + self.win * (after.stage == WIN and before.stage != WIN)


def relabel(program, state, move, after=None):
    """The same experience as it would have looked in every other stage. The world does not read the stage, so each copy is true."""
    t, copies = task(program), []
    for stage in t.stages:
        s = state.copy()
        s._stage = stage
        copies.append((s, move, t.step(s, move)))
    return copies


def play(program, choose, start=None, rng=None, limit=None):
    """Run a game. choose(state) gives a move. Returns the states and the moves."""
    t = task(program)
    rng = rng or random.Random(0)
    states, moves = [start or t.start(rng)], []
    while states[-1].stage not in (WIN, LOSE) and len(moves) < (limit or t.limit or 1000):
        moves.append(t.as_move(choose(states[-1])))
        states.append(t.step(states[-1], moves[-1], rng))
    return states, moves


def lessons(program, starts, teacher=None, most=None):
    """Which starts to teach with: the fewest whose best play contains every different decision, most new decisions per move first.
    A decision is what the student sees plus the moves that are right there. Returns [(start, decisions known after it)]."""
    t = task(program)
    teacher = teacher or best_teacher(t, starts)
    holds = []
    for s in starts:
        state, found, line = s, set(), teacher.way(s) or []
        for m in line:
            found.add((state.stage, tuple(map(str, t.view(state))), tuple(teacher.best(state))))
            state = t.step(state, m, random.Random(0))
        holds.append((s, found, len(line)))
    known, chosen = set(), []
    heap = [(-len(f) / max(1, n), i) for i, (_, f, n) in enumerate(holds) if f]
    heapq.heapify(heap)
    while heap and (most is None or len(chosen) < most):
        _, i = heapq.heappop(heap)
        s, found, n = holds[i]
        new = found - known
        if new and heap and len(new) / n < -heap[0][0]:  # others may be worth more by now
            heapq.heappush(heap, (-len(new) / n, i))
        elif new:
            known |= new
            chosen.append((s, len(known)))
    return chosen
