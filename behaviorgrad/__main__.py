"""python -m behaviorgrad report|teach|show|draw PROGRAM, where PROGRAM is workshop, run_up:JustGo, or any module:Class. draw also takes rules: planning:reserve."""
import importlib
import inspect
import sys

from . import Game, Machine, draw, play, report, signals, task, teacher


def find(name):
    module, _, cls = name.partition(":")
    try:
        module = importlib.import_module(f"behaviorgrad.programs.{module}")
    except ModuleNotFoundError as e:
        if e.name != f"behaviorgrad.programs.{module}":
            raise
        module = importlib.import_module(module)
    if cls:
        return getattr(module, cls)
    own = [c for _, c in inspect.getmembers(module, inspect.isclass) if c.__module__ == module.__name__]
    for kind in (Machine, Game):
        if found := [c for c in own if issubclass(c, kind)]:
            return min(found, key=lambda c: inspect.getsourcelines(c)[1])
    sys.exit(f"{module.__name__} has no bg.Game or bg.Machine")


def main(words):
    if len(words) != 2 or words[0] not in ("report", "teach", "show", "draw"):
        sys.exit(__doc__)
    program = find(words[1])
    if words[0] == "report":
        print(report(program))
    elif words[0] == "draw":
        print("wrote", draw(program))
    elif words[0] == "show":
        judge = teacher(program)
        moves = task(program).settings()
        states, played = play(program, lambda s: min(moves, key=lambda m: judge.after(s, m)))
        for s, m in zip(states, played):
            print(signals(program, s, judge), f"\n  plays {m}\n")
        print(states[-1])
    else:
        from .learn import teach
        print(teach(program, verbose=True))


if __name__ == "__main__":
    main(sys.argv[1:])
