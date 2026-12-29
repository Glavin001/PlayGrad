"""The derived signals are right: checked against brute force, against exact chances of winning, and on programs that are broken on purpose."""
import itertools
import math
import random

import pytest

import behaviorgrad as bg
from behaviorgrad.programs.addition import Adder
from behaviorgrad.programs.delivery import Deliver
from behaviorgrad.programs.doors import Doors
from behaviorgrad.programs.planning import reserve
from behaviorgrad.programs.roads import trip
from behaviorgrad.programs.scheduling import batch_time
from behaviorgrad.programs.workshop import MakeTool, Workshop
from behaviorgrad.report import _success
from behaviorgrad.solve import GAMMA


def brute(t, state, depth):
    """Fewest moves to win by trying every line of play."""
    if state.stage == bg.WIN:
        return 0
    if state.stage == bg.LOSE or not depth:
        return math.inf
    return 1 + min(brute(t, t.step(state, m), depth - 1) for m in t.moves)


def test_steps_to_win_match_trying_everything():
    t, sol = bg.task(MakeTool), bg.solve(MakeTool)
    for s in random.Random(0).sample(sol.states, 40):
        far = sol.steps(s)
        assert brute(t, s, 6) == (far if far <= 6 else math.inf)


def test_search_agrees_with_solving_everything():
    sol, look = bg.solve(MakeTool), bg.Search(MakeTool)
    assert [look.steps(s) for s in sol.states] == sol.far and look.kind == "exact"


def test_a_search_without_room_still_finds_a_win_and_says_it_is_a_guess():
    look = bg.Search(MakeTool, nodes=40)
    s = bg.task(MakeTool).start()
    assert 6 <= look.steps(s) < math.inf and look.kind == "estimated"


def test_costs_change_the_best_way():
    class Roads(bg.Game):
        at = bg.Choice("S", "A", "B", "T")
        def goal(s): return s.at == "T"

        @bg.action
        def drive(s, to: bg.Choice("A", "B", "T")):
            time = dict(SA=self_time[0], SB=self_time[1], AT=self_time[2], BT=self_time[3]).get(s.at + to if isinstance(s.at, str) else "")
            bg.need(time is not None)
            s.at = to
            return time
    ties = 0
    for self_time in itertools.product(range(1, 5), repeat=4):  # all 256 graphs
        a, b, c, d = self_time
        sol = bg.solve(Roads)
        s = sol.begin[0]
        best = {m.args[0][1] for m in sol.best(s)}
        assert sol.steps(s) == min(a + c, b + d)
        assert best >= {k for k, v in dict(A=a + c, B=b + d).items() if v == min(a + c, b + d)}
        ties += {"A", "B"} <= best
    assert ties == 44


def test_dice_are_averaged():
    """Taking the bolt last wins, but every trip with it can lose it. Checked by playing the best moves many times."""
    t, sol, rng = bg.task(Deliver), bg.solve(Deliver), random.Random(0)
    worth = []
    for _ in range(4000):
        states, moves = bg.play(t, lambda s: sol.best(s)[0], rng=rng)
        worth.append(GAMMA ** len(moves))
    assert GAMMA ** sol.steps(t.start()) == pytest.approx(sum(worth) / len(worth), abs=.005)


def test_every_option_is_judged():
    s = bg.signals(MakeTool, bg.task(MakeTool).start(trees=0, log=0, plank=2))
    told = {str(o.move): (o.allowed, o.regret, o.best) for o in s.options}
    assert told == dict(chop=(False, 1, False), cut=(False, 1, False), burn=(True, math.inf, False), carve=(True, 0, True), mine=(True, 0, True), build=(False, 1, False))
    assert (s.steps, s.kind, s.winnable) == (4, "exact", True) and "loses the game" in str(s)


def test_the_first_fatal_mistake_and_the_way_back():
    t = bg.task(MakeTool)
    r = bg.review(MakeTool, "chop cut burn burn mine burn chop cut".split(), t.start())
    assert [(m.at, m.regret) for m in r.mistakes] == [(2, 1), (3, 3), (5, 1)] and r.fatal is None  # the second tree still saves it
    states = [t.start()]
    for m in "chop cut burn burn chop cut".split():
        states.append(t.step(states[-1], m))
    for mistake, after in zip(r.mistakes, (states[3], states[4])):
        s = after
        for m in mistake.way_back:
            s = t.step(s, m)
        assert s.stage == bg.WIN
    r = bg.review(MakeTool, "chop cut chop cut burn burn burn burn burn mine".split())
    assert r.fatal.at == 8 and not r.won


# The reward

@pytest.mark.parametrize("program", [MakeTool, Deliver])
@pytest.mark.parametrize("teacher", [None, bg.Stages])
def test_the_reward_never_changes_which_move_is_best(program, teacher):
    """Solve the game for the derived reward from scratch. The best moves are those of the plain goal, in every state."""
    sol = bg.solve(program)
    pay = bg.Reward(program, teacher(program) if teacher else sol)
    plain = bg.Reward(program, sol, scale=1e-300)
    def best(pay):
        paid = [[[(p, j, pay(sol.states[i], sol.states[j])) for p, _, j in to] for to in row] for i, row in enumerate(sol.next)]
        value = [0.] * len(sol.states)
        for _ in range(700):
            value = [0. if s.stage in (bg.WIN, bg.LOSE) else max(sum(p * (r + GAMMA * value[j]) for p, j, r in to) for to in row) for s, row in zip(sol.states, paid)]
        after = [[sum(p * (r + GAMMA * value[j]) for p, j, r in to) for to in row] for row in paid]
        return [{m for m, a in enumerate(row) if a > max(row) - 1e-6} for row in after]
    for s, a, b, far in zip(sol.states, best(pay), best(plain), sol.far):
        if far < math.inf and s.stage not in (bg.WIN, bg.LOSE):
            assert a == b, s


def test_going_round_in_circles_pays_nothing():
    """Losing and regaining a stage. A fixed bonus per stage would pay every time round."""
    t = bg.task(Deliver)
    a, b = t.start(place="store", board=1), t.start(place="store", board=1, bolt=1)
    b._stage = "join"
    pay = bg.Reward(Deliver)
    assert pay(a, b) + pay(b, a) <= 0 < pay(a, b)
    assert all(pay(s, s) <= 0 for s in bg.solve(Deliver).states)  # nor does waiting


def test_experience_can_be_reused_in_every_stage():
    t = bg.task(Deliver)
    s = t.start(place="store", board=1)
    copies = bg.relabel(Deliver, s, t.move("take", part="bolt"))
    assert [(a.stage, b.stage) for a, _, b in copies] == [("collect", "join"), ("join", "join"), ("bring", "bring")]
    assert len({b.key()[1:] for _, _, b in copies}) == 1  # the world did the same in all of them


# How strong the signals are

def test_the_reported_gradient_of_winning_is_right():
    """Against finite differences of the exact chance to win."""
    sol = bg.solve(MakeTool)
    n, begin, limit = len(sol.states), [0], 12
    _, slope = _success(sol, begin, limit)
    for i in (0, 5, 17, 40):
        if sol.far[i] in (0, math.inf):
            continue
        total = 0
        for m in range(len(sol.task.moves)):
            v = []
            for h in (-1e-5, 1e-5):
                w = [math.exp(h * (k == m)) for k in range(6)]
                v.append(_success(sol, begin, limit, {i: [x / sum(w) for x in w]})[0])
            total += ((v[1] - v[0]) / 2e-5) ** 2
        assert slope[i] == pytest.approx(math.sqrt(total), rel=1e-3, abs=1e-9)


def test_the_plain_gradient_fades_with_length_and_the_derived_signal_does_not():
    """The planning result that shaped the design: a longer recipe leaves almost nothing of the gradient of winning."""
    def longer(parts):
        class Long(Workshop):
            part = bg.Count(0, parts)
            @bg.action
            def refine(s): bg.need(s.ore >= 1 and s.part < parts); s.ore -= 1; s.part += 1
            @bg.action
            def build(s): bg.need(s.handle >= 1 and s.part >= parts); s.handle -= 1; s.tool += 1
            def goal(s): return s.tool >= 1
        return Long
    plain, told, worth = [], [], []
    for parts in (1, 4, 8):
        out = bg.report(longer(parts))
        sol, by = bg.solve(longer(parts)), {}
        for far, x in zip(sol.far, _success(sol, [0], int(2 * sol.far[0]) + 1)[1]):
            if 0 < far < math.inf:
                by.setdefault(far, []).append(x)
        marks = sorted(by)
        plain.append(min(max(by[d]) for d in (marks[0], marks[len(marks) // 2], marks[-1])))
        told.append(min(b for _, b in out.strength.values()))
        worth.append(float(out["win value of an untrained student"]))
        assert out["wins by best moves"] == pytest.approx(1)
    assert plain[0] > 5 * plain[1] and plain[1] > 25 * plain[2] and min(told) > .5  # measured: 2.8e-3, 4.8e-4, 1.7e-5 against .6 throughout
    assert worth[0] > 1.5 * worth[1] > 4 * worth[2]  # .39, .21, .066. Without the limit on moves it fades more slowly


# Broken programs

class Coins(bg.Game):
    coin = bg.Count(0, 3)
    @bg.action
    def toss(s): s.coin = min(s.coin + 1, 3)
    @bg.action
    def drop(s): bg.need(s.coin >= 1); s.coin -= 1
    @bg.action
    def fly(s): bg.need(s.coin >= 9)


def problems(**parts):
    return " | ".join(bg.report(type("Broken", (bg.Machine,), dict(game=Coins) | parts))["problems"])


def test_the_report_finds_what_is_broken():
    done = lambda s: bg.WIN if s.coin >= 3 else None
    assert "fly is never allowed" in problems(a=done)
    assert "no stage leads to 'b'" in problems(a=done, b=done)
    assert "'b' can never lead to a win" in problems(a=lambda s: "b" if s.coin == 1 else bg.WIN if s.coin == 2 else None, b=lambda s: None)
    assert "no stage ever returns bg.WIN" in problems(a=lambda s: "b" if s.coin else None, b=lambda s: "a" if not s.coin else None)
    assert "never reached" in problems(a=lambda s: "b" if s.coin >= 5 else bg.WIN if s.coin >= 3 else None, b=done)
    assert "starts cannot be won" in problems(a=lambda s: bg.WIN if s.coin >= 5 else None)
    assert "there is no goal" in " ".join(bg.report(Coins)["problems"])


def test_the_report_finds_views_that_hide_what_matters():
    class Blind(bg.Machine):
        game = Coins
        coin2 = bg.Flag()
        def up(s):
            if s.coin >= 2: return "down"
        def down(s):
            if s.coin == 0: return bg.WIN
        def see(s): return ()
    assert not any("look the same" in p for p in bg.report(Blind)["problems"])  # the stage tells enough

    class Mixed(bg.Game):
        side = bg.Choice("left", "right", start=["left", "right"])
        done = bg.Flag()
        @bg.action
        def open(s, door: bg.Choice("left", "right")): s.done = s.side == door
        def goal(s): return s.done
        def see(s): return s.done
    out = bg.report(Mixed)
    assert any("look the same" in p for p in out["problems"]) and out["wins with these views, taught by the gradient"] == pytest.approx(.5, abs=.01)


def test_the_report_says_whether_the_gradient_copes_with_hidden_things():
    """In Doors the student can read a note first. In Mixed above there is nothing to read."""
    out = bg.report(Doors)
    assert out["wins with these views, taught by the gradient"] == pytest.approx(1) and any("look the same" in p for p in out["problems"])
    assert out["moves that never help a player who sees everything"] == ["look"]


def test_all_mistakes_are_listed_at_once():
    class Store(bg.Game):
        wood = bg.Count(start=2)
        chair = bg.Count()
        @bg.action
        def build(s): bg.need(s.wod >= 2); s.wood -= 2; s.chairs += 1
        @bg.action
        def sell(s, n): s.chair -= n

    class Wrong(bg.Machine):
        game = Store
        def make(s):
            if s.chair >= 1: return "sel"
        def sell(s):
            s.wood = 1
            return bg.WIN
    with pytest.raises(TypeError) as e:
        bg.task(Wrong)
    text = str(e.value)
    for part in ("Wrong has 5 mistakes", "build: no field 'wod'. Did you mean 'wood'? (test_bg_signals.py:", "build: no field 'chairs'. Did you mean 'chair'?",
                 "sell: say what each argument can be", "Wrong.make returns 'sel', which is not a stage. Did you mean 'sell'?", "Wrong.sell changes wood"):
        assert part in text, text


def test_the_report_of_a_calculation_names_every_input():
    out = bg.report(trip)
    assert out["gradient of SA"].startswith("0 to 1, 0 for") and out["problems"] == []
    assert "none, because of 0 + change[0] < 0 in planning.py:" in bg.report(reserve)["gradient of change[0]"]


def test_good_programs_have_no_problems():
    for program in (MakeTool, Deliver):
        assert bg.report(program)["problems"] == []


# Rules and lessons

def test_how_many_wrong_rules_survive():
    """The recorded table: 4 rules fit one example, 2 with a slope or close rates, 1 with rates far apart. 960 cases."""
    seed = 0
    def draw():
        nonlocal seed
        seed = (1664525 * seed + 1013904223) & 0xffffffff
        return seed / 4294967296
    counts = {}
    for seed in range(1, 11):
        for truth in bg.settings(batch_time):
            for _ in range(12):
                b = 10 + 20 * draw()
                w = dict(saw=b * (1.12 + .32 * draw()), forge=b, assembly=2 + 8 * draw())
                swapped = w | dict(saw=w["forge"], forge=w["saw"])
                shows = dict(base=[], slope=[], near=[(w, .98), (w, 1.02)], far=[(w, .5), (w, 1.5)], up=[(w, 1.5)], swap=[(swapped, 1.)], swap_near=[(swapped, 1.02)])
                for name, more in shows.items():
                    seen = [bg.see(batch_time, truth, ["rate"] if name == "slope" else [], **w, rate=1.)] + [bg.see(batch_time, truth, **v, rate=r) for v, r in more]
                    n = len(bg.rivals(batch_time, seen))
                    counts.setdefault(name, {}).setdefault(n, 0)
                    counts[name][n] += 1
    assert counts == dict(base={4: 960}, slope={2: 960}, near={2: 960}, far={1: 960}, up={1: 480, 2: 480}, swap={2: 960}, swap_near={1: 960})


def test_the_best_question_separates_the_most():
    seen = [bg.see(batch_time, dict(gate="both", machine="sawmill"), saw=24, forge=18, assembly=6, rate=1)]
    left = bg.rivals(batch_time, seen)
    pool = [dict(saw=24, forge=18, assembly=6, rate=r) for r in (.98, 1.02, 1.5, .5)]
    q = bg.question(batch_time, left, pool)
    assert len(left) == 4 and q.bits == 1.5 and q.inputs["rate"] in (.5, 1.5)
    assert bg.question(batch_time, left, pool, cost=lambda x: 9 if x["rate"] in (.5, 1.5) else 1).inputs["rate"] in (.98, 1.02)


def test_addition_lessons_are_as_few_as_possible():
    """All 200 column decisions fit into 128 problems out of 10,000, and no fewer: each of the 100 with a carry coming in needs its own problem,
    whose first column shows one of the 45 pairs that produce a carry. That leaves 55 pairs without one, at most two per problem."""
    t = bg.task(Adder)
    starts = [t.start(a=[x % 10, x // 10], b=[y % 10, y // 10]) for x in range(100) for y in range(100)]
    chosen = bg.lessons(t, starts, bg.solve(t, starts))
    assert (len(chosen), chosen[-1][1]) == (100 + math.ceil((100 - 45) / 2), 200)


def test_showing_the_columns_settles_what_the_sums_leave_open():
    """The recorded result: the same 128 problems, paired at random, show every column but their sums alone do not fix the carries. The derived decisions do."""
    t = bg.task(Adder)
    rng = random.Random(0)
    makes = [k for k in range(100) if k // 10 + k % 10 >= 10]
    rest = [k for k in range(100) if k not in makes]
    for _ in range(5):
        low = [makes[i % 45] for i in range(100)]
        rng.shuffle(low)
        pairs = list(zip(makes + rest, low)) + [(rest[i], rest[(i + 1) % 55]) for i in range(0, 55, 2)]
        starts = [t.start(a=[lo // 10, hi // 10], b=[lo % 10, hi % 10]) for hi, lo in pairs]
        sol = bg.solve(t, starts)
        rows = {}
        for s in starts:
            for m in sol.way(s):
                rows.setdefault(tuple(t.view(s)), set()).add(m)
                s = t.step(s, m)
        assert len(rows) == 200 and all(len(r) == 1 for r in rows.values())
        assert all(10 * dict(m.args)["carry"] + dict(m.args)["digit"] == sum(k) for k, (m,) in rows.items())


def test_a_coach_can_stand_in_for_a_solution():
    class Coached(MakeTool):
        def coach(s):
            if s.ore < 2: return "mine"
            return "build" if s.handle >= 1 else "carve" if s.plank >= 2 else "cut" if s.log >= 1 else "chop"
    sol, coach = bg.solve(Coached), bg.Coach(Coached)
    for s in sol.states:
        assert coach.steps(s) >= sol.steps(s)
    assert coach.steps(sol.begin[0]) == 6 and coach.kind == "estimated"
