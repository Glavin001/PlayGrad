"""BehaviorGrad: write the rules of a task as a short Python program and get the teacher for free. See docs/behaviorgrad.md."""
from .check import check, missing
from .draw import draw
from .freedom import accepts, either_order, follows, laws, lines, meaning, same
from .gradient import gradient
from .number import abs_ as abs, chance, cos, exp, log, max_ as max, min_ as min, need, opaque, sin, sqrt, step, tanh, where
from .outside import outside
from .program import LOSE, WIN, Choice, Count, Flag, Game, Machine, Many, Move, Real, Task, Thing, action, rule, task
from .record import INF, NoSteps
from .record import Table as table
from .report import report
from .rivals import fits, question, rivals, see, settings, slope, trace
from .signals import Reward, lessons, play, relabel, review, signals
from .solve import Coach, Search, Solution, Stages, TooLarge, solve, teacher


def __getattr__(name):  # these need JAX, so they are loaded when first used
    if name in ("teach", "Net"):
        from . import learn
        return getattr(learn, name)
    if name == "Grid":
        from .grid import Grid
        return Grid
    if name == "Tries":
        from .tries import Tries
        return Tries
    if name == "Batch":
        from .batch import Batch
        return Batch
    raise AttributeError(name)
