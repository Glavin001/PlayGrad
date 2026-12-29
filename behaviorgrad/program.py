"""What an author writes: a Game (state and actions), a Machine (stages of a task) or a rule (a calculation).

    class Shop(bg.Game):
        wood = bg.Count(start=2)
        chair = bg.Count()
        @bg.action
        def build(s): bg.need(s.wood >= 2); s.wood -= 2; s.chair += 1

    class MakeChair(bg.Machine):
        game = Shop
        def build(s):
            if s.chair >= 1: return bg.WIN

`task(MakeChair)` checks the program and gives the one object that everything else works on.
"""
import ast
import difflib
import functools
import inspect
import itertools
import math
import os
import random
import textwrap
from typing import NamedTuple

from .number import Num, Pick, Refused, Tape, closest, every, lack, library, nearest, plain

WIN, LOSE = "WIN", "LOSE"
PLAIN = "start", "setup", "coach", "see", "goal", "lost", "game", "limit"


# What values can be

class Kind:
    """A quantity: its range, and where it starts. start is a value, a (low, high) pair to draw from, or a list to draw from."""
    low = high = None

    def _start(self, start, default):
        self.start = default if start is None else start
        for end in self.starts() if isinstance(self.start, (list, tuple)) and self.starts() else ():
            self.check(end)

    def first(self, rng):
        if isinstance(self.start, list):
            return rng.choice(self.start)
        return self._between(rng, *self.start) if isinstance(self.start, tuple) else self.start

    def starts(self):
        """Every possible first value, or None if there are too many to count."""
        if isinstance(self.start, list):
            return self.start
        return self._all(*self.start) if isinstance(self.start, tuple) else [self.start]

    def draw(self, rng): return self._between(rng, self.low, self.high)
    def values(self): return None if None in (self.low, self.high) else self._all(self.low, self.high)
    def wrap(self, value, name): return Num(value, 0, None if None in (self.low, self.high) else (self.low, self.high), self.whole, name)
    def bare(self, value): return plain(value)
    def code(self, value): return value
    def check(self, value):
        if self.low is not None and value < self.low or self.high is not None and value > self.high:
            raise ValueError(f"{value} is outside {self.low} to {self.high}")


class Real(Kind):
    whole = False
    def __init__(self, low=None, high=None, unit="", start=None):
        self.low, self.high, self.unit = low, high, unit
        self._start(start, (low, high) if None not in (low, high) else 0.)
    def _between(self, rng, a, b): return rng.uniform(a, b)
    def _all(self, a, b): return None
    def __repr__(self): return f"Real({self.low}, {self.high})"


class Count(Kind):
    whole = True
    def __init__(self, low=0, high=None, unit="", start=None):
        self.low, self.high, self.unit = low, high, unit
        self._start(start, low)
    def _between(self, rng, a, b): return rng.randint(a, b)
    def _all(self, a, b): return list(range(a, b + 1))
    def __repr__(self): return f"Count({self.low}, {self.high})"


class Flag(Count):
    def __init__(self, start=False):
        super().__init__(0, 1, start=start)
    def wrap(self, value, name): return super().wrap(value if library(value) else int(value), name)
    def bare(self, value):
        value = plain(value)
        return value if library(value) else int(value)


class Choice(Kind):
    def __init__(self, *options, start=None):
        self.options = options
        self._start(start, options[0])
    def draw(self, rng): return rng.choice(self.options)
    def values(self): return list(self.options)
    def wrap(self, value, name): return Pick(value if library(value) else self.options.index(value), self.options, name)
    def code(self, value): return value if library(value) else self.options.index(value)
    def check(self, value):
        if value not in self.options:
            raise ValueError(f"{value!r} is not one of {self.options}")
    def __repr__(self): return f"Choice{self.options}"


class Many(Kind):
    """A row of n quantities: s.stock[i]. In a rule, over= names the place of each: bg.Many(bg.Real(1, 5), over=[(0, 1), (0, 2)]) arrives as a dict, slow[0, 1]."""
    def __init__(self, kind, n=None, start=None, over=None):
        self.over = None if over is None else list(over)
        if n is None and over is None:
            raise TypeError("bg.Many needs a number of quantities, or over= with their places")
        self.kind, self.n, self.given = kind, len(self.over) if n is None else n, start
    def place(self, i):
        """The place of number i as whole numbers"""
        place = i if self.over is None else self.over[i]
        return place if isinstance(place, tuple) else (place,)
    def name(self, i): return f"[{','.join(map(str, self.place(i)))}]"
    def flat(self, values):
        """A list of n numbers, whether the caller gave a list or a dict with places"""
        return [values[at] for at in self.over] if self.over is not None and hasattr(values, "items") else values
    def row(self, values):
        """What the author's code gets"""
        if self.over is None or hasattr(values, "items"):
            return values
        if len(values) != self.n:
            raise ValueError(f"{self.n} numbers expected, one for every place, not {len(values)}")
        return dict(zip(self.over, values))
    def first(self, rng): return [self.kind.first(rng) for _ in range(self.n)] if self.given is None else list(self.given)
    def starts(self):
        if self.given is not None:
            return [list(self.given)]
        one = self.kind.starts()
        return None if one is None or len(one) ** self.n > 1e6 else [list(p) for p in itertools.product(one, repeat=self.n)]
    def draw(self, rng): return [self.kind.draw(rng) for _ in range(self.n)]
    def values(self): return None
    def wrap(self, value, name): return [self.kind.wrap(value[i], name + self.name(i)) for i in range(self.n)]
    def bare(self, value):
        if len(value) != self.n:
            raise ValueError(f"a row of {self.n} became a row of {len(value)}")
        return [self.kind.bare(v) for v in value]
    def code(self, value): return [self.kind.code(v) for v in value]
    def check(self, value): [self.kind.check(v) for v in value]
    def __repr__(self): return f"Many({self.kind}, {self.n})"


class Thing(Kind):
    """Any Python object, for worlds this language cannot look into. Actions must replace it, not change it in place."""
    def __init__(self, start): self.start = start
    def first(self, rng): return self.start(rng) if callable(self.start) else self.start
    def starts(self): return None if callable(self.start) else [self.start]
    def values(self): return None
    def wrap(self, value, name): return value
    def bare(self, value): return value
    def check(self, value): pass


# What an author writes

class Game:
    """State fields and actions. May define goal(s), lost(s), see(s), coach(s), limit, and setup(s) for first values that depend on each other."""


class Machine:
    """Stages of a task. Each method is a stage: it looks at the state and returns the name of the next stage, bg.WIN, bg.LOSE, or nothing to stay."""
    game = None


def action(f):
    """Marks a method as something the player can do. It may return its cost, for example the time it takes. Otherwise it costs 1."""
    f.is_action = True
    return f


def rule(f):
    """A calculation. Arguments before the * are what a student sees. Choices after it are what a student has to work out."""
    kinds = {k: p.annotation for k, p in inspect.signature(f, eval_str=True).parameters.items()}
    for k, kind in kinds.items():
        if not isinstance(kind, Kind):
            raise TypeError(f"{f.__name__}: say what {k} can be, for example {k}: bg.Real(0, 10)")
    if any(getattr(kind, "over", None) is not None for kind in kinds.values()):
        inner, shape = f, inspect.signature(f)

        @functools.wraps(inner)
        def f(*args, **named):
            given = shape.bind(*args, **named).arguments
            return inner(**{k: kinds[k].row(v) if isinstance(kinds[k], Many) else v for k, v in given.items()})
    f.kinds = kinds
    f.hidden = [k for k, p in inspect.signature(f).parameters.items() if p.kind is p.KEYWORD_ONLY]
    f.seen = [k for k in kinds if k not in f.hidden]
    return f


def is_rule(program):
    """A bg.rule, and not a Game, a Machine, a Task or a bg.check"""
    return inspect.isfunction(program) and hasattr(program, "kinds") and not hasattr(program, "answer")


# The checked program

class State:
    """Values of all fields, and the current stage. Copies are cheap and nothing outside is shared, so any moment can be replayed."""
    __slots__ = "_stage",

    @property
    def stage(self): return self._stage

    def copy(self):
        new = object.__new__(type(self))
        for f in self.fields:
            value = getattr(self, f)
            setattr(new, f, value[:] if type(value) is list else value)
        new._stage = self._stage
        return new

    def key(self):
        values = (getattr(self, f) for f in self.fields)
        return (self._stage, *(tuple(v) if type(v) is list else v for v in values))

    def dict(self): return {f: getattr(self, f) for f in self.fields}
    def __eq__(self, o): return type(o) is type(self) and self.key() == o.key()
    def __hash__(self): return hash(self.key())
    def __repr__(self): return f"{self._stage}({', '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in self.dict().items())})"


class Move(NamedTuple):
    """An action with its arguments filled in."""
    name: str
    args: tuple = ()
    def __str__(self): return f"{self.name}({', '.join(f'{k}={v}' for k, v in self.args)})" if self.args else self.name
    __repr__ = __str__


class Gap(NamedTuple):
    """One unmet condition, and for quantities by how much it is missed."""
    text: str
    by: float
    amount: bool = True
    def __str__(self): return f"{self.text}, off by {self.by:.4g}" if self.amount else self.text


class Task:
    def __init__(self, program):
        machine = program if issubclass(program, Machine) else None
        game = machine.game if machine else program
        if not (isinstance(game, type) and issubclass(game, Game)):
            raise TypeError(f"{program.__name__} needs a line `game = ...` that names a bg.Game")
        self.name, self.program = program.__name__, program
        parts = {**_members(game), **(_members(machine) if machine else {})}
        self.watched = [k for k, v in _members(machine).items() if isinstance(v, Kind)] if machine else []  # the machine's own fields
        self.fields = {k: v for k, v in parts.items() if isinstance(v, Kind)}
        self.actions = {k: v for k, v in _members(game).items() if getattr(v, "is_action", False)}
        special = {k: getattr(program, k, None) or getattr(game, k, None) for k in PLAIN}
        self.see, self.coach, self.limit, self.setup = (special[k] for k in ("see", "coach", "limit", "setup"))
        if machine:
            self.rules = {k: v for k, v in _members(machine).items() if inspect.isfunction(v) and k not in PLAIN and k[0] != "_"}
        elif special["goal"]:
            goal, lost = special["goal"], special["lost"]
            self.rules = {"play": lambda s: WIN if goal(s) else LOSE if lost and lost(s) else None}
        else:
            self.rules = {"play": lambda s: None}
        self.State = type(self.name, (State,), {"__slots__": tuple(self.fields), "fields": tuple(self.fields)})
        wrong = []  # all mistakes, so that the author sees them at once
        if not self.actions:
            wrong.append(TypeError(f"{self.name} has no actions. Mark them with @bg.action"))
        if not self.rules:
            wrong.append(TypeError(f"{self.name} has no stages"))
        for k, f in self.actions.items():
            if "stage" in f.__code__.co_names:
                wrong.append(TypeError(f"{k} reads the stage. The world must not depend on the task, or its experience cannot be reused between stages"))
        written = self.actions | (self.rules if machine else {}) | {k: special[k] for k in ("setup", "see", "goal", "lost") if special[k]}
        for k, f in written.items():
            wrong += [AttributeError(f"{k}: no field {x!r}{_close(x, self.fields)} ({where})") for x, where in _strangers(f, self.State)]
        self.kinds = {k: {n: p.annotation for n, p in list(inspect.signature(f, eval_str=True).parameters.items())[1:]} for k, f in self.actions.items()}
        self.controls, self.moves = None, []
        for k, kinds in self.kinds.items():
            if any(not isinstance(v, Kind) for v in kinds.values()):
                wrong.append(TypeError(f"{k}: say what each argument can be, for example amount: bg.Count(1, 3)"))
                continue
            values = {n: v.values() for n, v in kinds.items()}
            if None in values.values():
                if len(self.actions) > 1:
                    wrong.append(TypeError(f"{k} takes a continuous number, so it must be the only action. Give it the other controls as arguments"))
                self.controls = kinds
            else:
                self.moves += [Move(k, tuple(zip(values, v))) for v in itertools.product(*values.values())]
        self.stages = list(self.rules)
        unknown = {str(e).split(":")[0] for e in wrong if isinstance(e, AttributeError)}
        if "setup" not in unknown:
            self._graph(wrong, unknown | ({"play"} if unknown & {"goal", "lost"} else set()))
        if len(wrong) == 1:
            raise wrong[0]
        if wrong:
            kind = type(wrong[0]) if len({type(e) for e in wrong}) == 1 else TypeError
            raise kind(f"{self.name} has {len(wrong)} mistakes:\n" + "\n".join(f"  {e}" for e in wrong))

    # Running

    def start(self, rng=None, **given):
        """A first state. Fields named here are set, the rest start as declared."""
        rng = rng or random.Random(0)
        s = object.__new__(self.State)
        for k, kind in self.fields.items():
            value = given.pop(k) if k in given else kind.first(rng)
            kind.check(value)
            setattr(s, k, kind.bare(value))
        if given:
            raise ValueError(f"{self.name} has no {', '.join(given)}")
        s._stage = self.stages[0]
        if self.setup:
            self.setup(s)
        return self._settle(s)

    def starts(self, most=20000):
        """Every possible first state, or None."""
        values = [k.starts() for k in self.fields.values()]
        if None in values or math.prod(map(len, values)) > most:
            return None
        return [self.start(**dict(zip(self.fields, v))) for v in itertools.product(*values)]

    def move(self, name, **args):
        if isinstance(name, Move):
            return name
        if name not in self.actions:
            raise ValueError(f"no action {name!r}{_close(name, self.actions)}")
        kinds = self.kinds[name]
        if set(args) != set(kinds):
            raise ValueError(f"{name} takes {', '.join(kinds) or 'no arguments'}")
        for k, v in args.items():
            kinds[k].check(plain(v))
        return Move(name, tuple(args.items()))

    def said(self, answer):
        """What a coach may answer: "chop", ("place", dict(at=2)), a Move, or for continuous controls their values. As a Move, or as pairs of control and value."""
        if self.controls:
            if isinstance(answer, Move):
                return answer.args
            return list(answer.items() if isinstance(answer, dict) else zip(self.controls, answer if isinstance(answer, (list, tuple)) else [answer]))
        return self.move(answer[0], **answer[1]) if type(answer) is tuple else self.move(answer)

    def as_move(self, answer):
        said = self.said(answer)
        return self.move(*self.actions, **dict(said)) if self.controls else said

    def settings(self, n=5):
        """The moves, or for continuous controls a grid of moves with n values per control."""
        if not self.controls:
            return self.moves
        name, = self.actions
        rows = [k.values() or [k.low + (k.high - k.low) * i / (n - 1) for i in range(n)] for k in self.controls.values()]
        return [Move(name, tuple(zip(self.controls, v))) for v in itertools.product(*rows)]

    def _act(self, s, move):
        """Runs an action and then the machine. Returns the state after it, whether the action was allowed and its cost. A refused action changes no field."""
        new, ok = s.copy(), True
        try:
            cost = self.actions[move.name](new, **dict(move.args))
            cost = 1 if cost is None else cost
        except Refused:
            new, ok, cost = s.copy(), False, 1
        except AttributeError as e:
            raise AttributeError(f"{move.name}: no field {e.name!r}{_close(e.name, self.fields)}") from None
        new._stage = self._advance(new)
        return new, ok, cost

    def _advance(self, s):
        """One turn of the reward machine."""
        try:
            to = self.rules[s._stage](s)
        except AttributeError as e:
            raise AttributeError(f"{s._stage}: no field {e.name!r}{_close(e.name, self.fields)}") from None
        return s._stage if to is None else to

    def step(self, state, move, rng=None):
        """The state after one move. The given state is not touched."""
        if state._stage in (WIN, LOSE):
            return state
        if rng is None:
            new = self._act(state, self.move(move))[0]
        else:
            with Tape(rng):
                new = self._act(state, self.move(move))[0]
        return self._settle(new)

    def outcomes(self, state, move):
        """Whether the move is allowed, and everything it can lead to as (chance, cost, state)."""
        if state._stage in (WIN, LOSE):
            return True, [(1, 0, state)]
        paths = every(lambda: self._act(state, move), luck=True)
        ways = [(p.weight, p.result[2], self._settle(p.result[0])) for p in paths]
        if any(cost <= 0 for _, cost, _ in ways):
            raise ValueError(f"{move} returned {min(w[1] for w in ways)}. An action returns nothing, or what it costs: a number above 0")
        return paths[0].result[1], ways

    def _settle(self, s):
        for k, kind in self.fields.items():
            setattr(s, k, kind.bare(getattr(s, k)))
        return s

    # Looking inside

    def view(self, s):
        """What a student sees, as a flat list. Everything, unless the author wrote see(s)."""
        seen = self.see(s) if self.see else [getattr(s, k) for k in self.fields]
        return list(_flat(seen))

    def wrap(self, state):
        """The same state on numbers that remember."""
        s = object.__new__(self.State)
        for k, kind in self.fields.items():
            setattr(s, k, kind.wrap(getattr(state, k), k))
        s._stage = state._stage
        return s

    def allowed(self, state, move):
        """(True, []) or (False, what is missing)."""
        s = self.wrap(state)

        def run():
            self.actions[move.name](s.copy(), **dict(move.args))
        open_ = [p for p in every(run) if not p.refused]
        best = closest(open_)
        if best is None:
            return False, []
        gaps = _gaps(best)
        return not gaps, gaps

    def exits(self, state):
        """For each stage the machine could go to next: the distance to it, and what is missing."""
        if state._stage in (WIN, LOSE):
            return {}
        s, ways = self.wrap(state), {}
        for p in every(lambda: self._advance(s.copy())):
            ways.setdefault(p.result, []).append(p)
        found = {}
        for to, paths in ways.items():
            best = closest(paths)
            found[to] = float(lack(best)), _gaps(best)
        return found

    def ahead(self, state):
        """Stages left, counting the way through the current one as a fraction. 0 is won. Every later stage is ahead of every earlier one."""
        return float(self._ahead(state._stage, lambda: self._advance(self.wrap(state).copy())))

    def _ahead(self, stage, run):
        if stage == WIN:
            return 0.
        left = self.hops.get(stage)
        if stage == LOSE or left is None:
            return len(self.stages) + 1.
        d = nearest([p for p in every(run) if self.hops.get(p.result, math.inf) < left])
        return left - 1 + d / (1 + d)

    def _graph(self, wrong, skip):
        """Which stage can lead to which, found by trying every answer in every stage. Adds the mistakes it finds to `wrong`. Stages in `skip` have one already."""
        probe = self.start()
        self.graph = {}
        for stage in self.stages:
            self.graph[stage] = set()
            if stage in skip:
                continue
            probe._stage = stage
            s = self.wrap(probe)

            def run():
                new = s.copy()
                to = self._advance(new)
                for k in self.fields:
                    if k not in self.watched and _tree(getattr(new, k)) != _tree(getattr(s, k)):
                        raise TypeError(f"{self.name}.{stage} changes {k}. A machine watches the world, only actions change it")
                return to
            try:
                to = {p.result for p in every(run)}
            except (TypeError, ValueError, AttributeError) as e:
                wrong.append(e)
                continue
            strange = sorted(map(str, to - {WIN, LOSE, *self.stages}))
            wrong += [ValueError(f"{self.name}.{stage} returns {t!r}, which is not a stage{_close(t, self.stages)}") for t in strange]
            self.graph[stage] = {t for t in to if str(t) not in strange} - {stage}
        self.hops, edge = {WIN: 0}, {WIN}
        while edge:  # stages from each stage to the win
            edge = {s for s, to in self.graph.items() if s not in self.hops and to & edge}
            self.hops |= {s: 1 + min(self.hops[t] for t in self.graph[s] if t in self.hops) for s in edge}

    def __repr__(self): return f"Task({self.name}: {len(self.fields)} fields, {'controls ' + ', '.join(self.controls) if self.controls else f'{len(self.moves)} moves'}, stages {' > '.join(self.stages)})"


def _tree(v): return [_tree(x) for x in v] if isinstance(v, list) else getattr(v, "tree", v)


def _flat(v):
    if isinstance(v, (list, tuple, dict)):
        for x in v.values() if isinstance(v, dict) else v:
            yield from _flat(x)
    else:
        yield v


def _gaps(path):
    found = []
    for f, answer in path.asked:
        by = f.lack(answer, scaled=False)
        if by or bool(f.truth) != answer:
            found.append(Gap(f.say(answer), float(by), not f.words))
    return found


def _members(cls):
    """Everything the author wrote, in order, with inherited parts first."""
    found = {}
    for c in reversed(cls.__mro__):
        if c not in (object, Game, Machine):
            found |= {k: v for k, v in vars(c).items() if not k.startswith("__")}
    return found


def _strangers(f, State):
    """(name, file:line) for everything that a function reads from or writes to its state and that does not exist. Found in its source, so in every branch."""
    try:
        lines, first = inspect.getsourcelines(f)
        tree = ast.parse(textwrap.dedent("".join(lines))).body[0]
    except (OSError, TypeError, SyntaxError, IndexError):
        return []  # no source of its own, for example a lambda. Running it finds the first mistake
    if not isinstance(tree, ast.FunctionDef) or not tree.args.args:
        return []
    s, found = tree.args.args[0].arg, {}
    for x in ast.walk(tree):
        if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id == s and not hasattr(State, x.attr):
            found.setdefault(x.attr, f"{os.path.basename(f.__code__.co_filename)}:{first + x.lineno - 1}")
    return list(found.items())


def _close(word, words):
    near = difflib.get_close_matches(str(word), list(words), 1)
    return f". Did you mean {near[0]!r}?" if near else f". There are: {', '.join(words)}"


@functools.lru_cache(maxsize=None)
def _task(program): return Task(program)


def task(program):
    """The checked form of a Game or Machine. Checked once, then remembered."""
    return program if isinstance(program, Task) else _task(program)
