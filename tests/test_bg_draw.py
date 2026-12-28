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
    parts = {p["along"]: p for p in drawn(tmp_path, batch_time, saw=24., forge=18., assembly=6., rate=1.5)}
    (kink,), (other,) = parts["saw"]["breaks"], parts["rate"]["breaks"]
    assert kink["kind"] == "kink" and kink["x"] == pytest.approx(27) and kink["slopes"] == pytest.approx([0, 2 / 3], abs=1e-5)
    assert other["x"] == pytest.approx(4 / 3, abs=1e-5) and other["slopes"] == pytest.approx([-13.5, 0], abs=1e-4)  # curved before, flat after
    assert parts["assembly"]["breaks"] == [] and all(p["slope"] == 1 for p in parts["assembly"]["line"])
    row = {p["along"]: p for p in drawn(tmp_path, reserve, change=[-1, 4, -5, 2])}
    assert len(row) == 4 and [(b["x"], b["slopes"]) for b in row["change[0]"]["breaks"]] == [(pytest.approx(1), [-1, 0])]  # max(0, 1 - change[0])
    assert len(drawn(tmp_path, reserve)) == 4  # a row is made up if none is given


def test_a_jump_is_drawn_as_a_jump(tmp_path):
    @bg.rule
    def fee(weight: bg.Real(0, 10)): return 5 + weight if weight > 3 else 2 * weight
    (jump,), = [p["breaks"] for p in drawn(tmp_path, fee)]
    assert jump["kind"] == "jump" and jump["x"] == pytest.approx(3, abs=1e-5) and jump["y"] == pytest.approx([6, 8], abs=1e-5) and jump["slopes"] == pytest.approx([2, 1])


def test_a_game_shows_every_option_with_its_cost(tmp_path):
    cells, strength = drawn(tmp_path, MakeTool, moves=["chop", "cut", "burn", "burn"])
    look = bg.signals(MakeTool, bg.task(MakeTool).start())
    assert cells["steps"][0] == look.steps and [c["best"] for c in cells["cells"][0]] == [o.best for o in look.options]
    assert not cells["won"] and [cells["rows"][i] for i in cells["played"]] == ["chop", "cut", "burn", "burn"]
    assert all(judged > .4 for _, _, judged in strength["rows"]) and strength["rows"][-1][1] < 1e-3


def test_every_example_can_be_drawn(tmp_path):
    from behaviorgrad.programs import addition, delivery, planning, recipes
    for program in (addition.Adder, delivery.Deliver, recipes.Book, planning.route):
        assert drawn(tmp_path, program)
    assert drawn(tmp_path, delivery.Deliver)[0]["won"]  # with dice


def test_a_control_shows_where_looking_ahead_and_the_plain_slope_disagree(tmp_path):
    pytest.importorskip("jax")
    from behaviorgrad.programs.run_up import JustGo
    maps = {p["show"]: p for p in drawn(tmp_path, JustGo)}
    def at(show, x, v):
        p = maps[show]
        i, j = (round((q - a[1]) / (a[2] - a[1]) * (p["across"] - 1)) for q, a in ((x, p["x"]), (v, p["y"])))
        return p["values"][j * p["across"] + i]
    assert at("ahead", -.3, 0) == -1 and at("slope", -.3, 0) == 1  # back away first, says one. Forward, says the other
    assert at("ahead", -1.5, 0) == at("slope", -1.5, 0) == 1
