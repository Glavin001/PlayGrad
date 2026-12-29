"""The pages of bg.draw hold what the language says. How they look has to be checked by eye."""
import json
import re

import pytest

import behaviorgrad as bg
from behaviorgrad.programs.scheduling import batch_time
from behaviorgrad.programs.planning import reserve
from behaviorgrad.programs.workshop import MakeTool


def drawn(tmp_path, program, **options):
    page = bg.draw(program, tmp_path / "page.html", **options).read_text()
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)[1])["parts"]


def test_a_rule_shows_its_kinks_at_the_exact_place(tmp_path):
    surface, *parts = drawn(tmp_path, batch_time, saw=24., forge=18., assembly=6., rate=1.5)
    assert surface["names"] == ["forge decides", "sawmill decides"]
    parts = {p["along"]: p for p in parts}
    (kink,), (other,) = parts["saw"]["breaks"], parts["rate"]["breaks"]
    assert kink["kind"] == "kink" and kink["x"] == pytest.approx(27) and kink["slopes"] == pytest.approx([0, 2 / 3], abs=1e-5)
    assert other["x"] == pytest.approx(4 / 3, abs=1e-5) and other["slopes"] == pytest.approx([-13.5, 0], abs=1e-4)  # curved before, flat after
    assert parts["assembly"]["breaks"] == [] and all(p["slope"] == 1 for p in parts["assembly"]["line"])
    surface, *row = drawn(tmp_path, reserve, change=[-1, 4, -5, 2])
    assert surface["names"] == ["slope -1 and -1", "slope 0 and 0"]
    row = {p["along"]: p for p in row}
    assert len(row) == 4 and [(b["x"], b["slopes"]) for b in row["change[0]"]["breaks"]] == [(pytest.approx(1), [-1, 0])]  # max(0, 1 - change[0])
    assert len(drawn(tmp_path, reserve)) == 5  # a row is made up if none is given


def test_a_jump_is_drawn_as_a_jump(tmp_path):
    @bg.rule
    def fee(weight: bg.Real(0, 10)): return 5 + weight if weight > 3 else 2 * weight
    (jump,), = [p["breaks"] for p in drawn(tmp_path, fee)]
    assert jump["kind"] == "jump" and jump["x"] == pytest.approx(3, abs=1e-5) and jump["y"] == pytest.approx([6, 8], abs=1e-5) and jump["slopes"] == pytest.approx([2, 1])


def test_a_game_shows_every_option_with_its_cost(tmp_path):
    _, cells, strength = drawn(tmp_path, MakeTool, moves=["chop", "cut", "burn", "burn"])
    look = bg.signals(MakeTool, bg.task(MakeTool).start())
    assert cells["steps"][0] == look.steps and [c["best"] for c in cells["cells"][0]] == [o.best for o in look.options]
    assert not cells["won"] and [cells["rows"][i] for i in cells["played"]] == ["chop", "cut", "burn", "burn"]
    assert all(judged > .4 for _, _, judged in strength["rows"]) and strength["rows"][-1][1] < 1e-3


def test_every_example_can_be_drawn(tmp_path):
    from behaviorgrad.programs import addition, delivery, planning, recipes
    for program in (addition.Adder, delivery.Deliver, recipes.Book, planning.route):
        assert drawn(tmp_path, program)
    assert next(p for p in drawn(tmp_path, delivery.Deliver) if p["type"] == "cells")["won"]  # with dice


def test_the_river_holds_every_way_to_win(tmp_path):
    """The numbers are counted again from the page alone: the ways to win, and how often random play wins."""
    river, sol = drawn(tmp_path, MakeTool)[0], bg.solve(MakeTool)
    nodes = river["nodes"]
    def ways(i): return 1 if nodes[i]["end"] == "WIN" else sum(ways(to[0][1]) for to, c in zip(nodes[i]["to"], nodes[i]["costs"]) if c == 0)
    assert len(nodes) == len(sol.states) and river["ways"] == ways(river["begin"][0]) == 10
    assert sum(q["steps"] is None for q in nodes) == sum(f == float("inf") for f in sol.far)
    limit, here = 2 * river["columns"] - 1, {river["begin"][0]: 1.}  # as many moves as in the report
    for _ in range(limit):
        new = {}
        for i, h in here.items():
            for to in nodes[i]["to"] or [[[len(river["moves"]), i]]]:
                for p, j in to:
                    new[j] = new.get(j, 0) + h * p / len(river["moves"])
        here = new
    assert sum(h for i, h in here.items() if nodes[i]["end"] == "WIN") == pytest.approx(bg.report(MakeTool)["wins by random play"])


def test_a_control_shows_where_looking_ahead_and_the_plain_slope_disagree(tmp_path):
    pytest.importorskip("jax")
    from behaviorgrad.programs.run_up import JustGo
    land, *maps = drawn(tmp_path, JustGo)
    maps = {p["show"]: p for p in maps}
    won = {s["name"]: s["won"] for s in land["signals"]}
    assert won["distance"][0] == -1 and won["ahead"][0] == 27  # the first one begins at the real start
    assert all(w >= 0 for w in won["ahead"]) and sum(w >= 0 for w in won["win"]) < 30
    def at(show, x, v):
        p = maps[show]
        i, j = (round((q - a[1]) / (a[2] - a[1]) * (p["across"] - 1)) for q, a in ((x, p["x"]), (v, p["y"])))
        return p["values"][j * p["across"] + i]
    assert at("ahead", -.3, 0) == -1 and at("slope", -.3, 0) == 1  # back away first, says one. Forward, says the other
    assert at("ahead", -1.5, 0) == at("slope", -1.5, 0) == 1


def test_a_whole_number_without_a_slope_is_drawn_as_points(tmp_path):
    @bg.rule
    def ones(a: bg.Count(0, 9), b: bg.Count(0, 9)): return (a + b) % 10
    _, line, _ = drawn(tmp_path, ones, b=4)
    assert [p["y"] for p in line["line"]] == [4, 5, 6, 7, 8, 9, 0, 1, 2, 3] and {p["slope"] for p in line["line"]} == {None}
