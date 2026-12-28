"""What has to be right, and what is up to the student."""
import itertools
import random

import behaviorgrad as bg
from behaviorgrad.programs.planning import reserve
from behaviorgrad.programs.scheduling import batch_time
from behaviorgrad.programs.workshop import MakeTool


@bg.rule
def careful(change: bg.Many(bg.Count(-5, 5), 4)):
    """The same rule as `reserve`, written by someone who also counts."""
    stock = low = count = when = 0
    for c in change:
        stock = stock + c
        count += 1
        if stock < low: low, when = stock, count
        bg.step(stock=stock, low=low, count=count, when=when)
    return -low


def tree(change):
    """Joins halves, so it could run in parallel. (net, need)"""
    if len(change) < 2:
        return (change[0], max(0, -change[0])) if change else (0, 0)
    (a, need_a), (b, need_b) = tree(change[:len(change) // 2]), tree(change[len(change) // 2:])
    return a + b, max(need_a, need_b - a)


def backwards(change):
    need = 0
    for c in reversed(change):
        need = max(0, need - c)
    return need


def prefixes(change): return -min([0] + [sum(change[:i + 1]) for i in range(len(change))])
def total(change): return max(0, -sum(change))


def held(f, **hidden): return {law.text for law in bg.laws(f, **hidden) if law.holds}


def test_laws_are_found_and_broken_ones_come_with_the_pair_that_breaks_them():
    assert held(reserve) == {"more change never raises the result", "doubling change doubles the result"}
    broken = next(law for law in bg.laws(reserve) if law.text == "the order of change does not matter")
    a, b = broken.example
    assert not broken.holds and sorted(a["change"]) == sorted(b["change"]) and reserve(**a) != reserve(**b)
    both = held(batch_time, gate="both", machine="sawmill")
    assert "more rate never raises the result" in both and "doubling saw and forge and assembly doubles the result" in both
    assert "forge does not matter" in held(batch_time, gate="planks", machine="sawmill")


def test_a_law_can_judge_any_solution():
    law = next(law for law in bg.laws(reserve) if law.text == "more change never raises the result")
    assert law.kept_by(backwards) == 1 and law.kept_by(lambda change: sum(change)) < 1


def test_stretches_mean_the_same_exactly_when_net_and_need_agree():
    """The paper-and-pencil answer is the pair (net change, stock needed). It is found without being told."""
    parts = [list(p) for p in itertools.product(range(-5, 6), repeat=2)]
    groups = bg.same(reserve, "change", parts)
    assert sorted(sorted(g) for g in groups) == sorted(sorted(g) for _, g in _by(tree, parts).items()) and len(groups) == 46


def _by(key, parts):
    out = {}
    for p in parts:
        out.setdefault(key(p), []).append(p)
    return out


def test_facts_are_told_from_habits():
    for rule in (reserve, careful):
        found = bg.meaning(rule)
        assert found.facts == ["stock", "low"] and found.enough
    assert set(bg.meaning(careful).method) == {"count", "when"}
    a, b = bg.meaning(careful).method["count"]
    assert tree(a) == tree(b) and len(a) != len(b)


def test_only_the_authors_steps_reject_other_correct_solutions():
    out = bg.accepts(reserve, dict(tree=lambda change: tree(change)[1], backwards=backwards, prefixes=prefixes, total=total))
    assert out.free == ["answers", "slopes", "laws", "meaning"] and out.strict == ["steps"] and out.wrong == ["total"]


def test_copying_one_game_rejects_players_who_are_just_as_good():
    sol, rng = bg.solve(MakeTool), random.Random(0)
    out = bg.accepts(MakeTool, dict(first=lambda s: sol.best(s)[0], last=lambda s: sol.best(s)[-1], mixed=lambda s: rng.choice(sol.best(s)),
                                    slower=lambda s: "chop" if s.trees else sol.best(s)[0], careless=lambda s: "burn" if s.plank else sol.best(s)[0]), tries=5)
    assert out.wrong == ["careless"] and out.table["one perfect game"] == dict(first=True, last=False, mixed=False, slower=False)
    assert all(out.table["a win in time"].values()) and out.table["the best options"] == dict(first=True, last=True, mixed=True, slower=False)


def test_best_games_are_counted_and_moves_that_do_not_depend_on_each_other_are_found():
    sol = bg.solve(MakeTool)
    start = sol.begin[0]
    count = lambda s, left: 1 if s.stage == bg.WIN else sum(count(sol.task.step(s, m), left - 1) for m in sol.task.moves if left and sol.steps(sol.task.step(s, m)) == left - 1)
    assert bg.lines(sol) == [count(start, int(sol.steps(start)))] == [10]
    pairs = {frozenset(map(str, p)) for p in bg.either_order(MakeTool, sol.task.start(log=1, plank=2))}
    assert frozenset(("chop", "mine")) in pairs and frozenset(("burn", "carve")) not in pairs  # both need the same planks
