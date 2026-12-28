"""Check native fixed-step clocks and replay all captured action prefixes."""

import math

import pytest

from playgrad import runtime
from playgrad.files import read, sha
from playgrad.player_clock import command_ticks
from playgrad.player_episode import Episode
from reference.player_duration import commands
from scripts.player_duration import ROOT, check, load

GAMES = tuple(t.split("/")[1] for t in runtime.TASKS if t.startswith("player1/"))


def test_duration_validation_and_tick_order():
    assert command_ticks({}) == 12
    for value in (None, True, False, 0, 0.9, 10000.01, "200", math.inf, math.nan):
        with pytest.raises(ValueError, match="duration_ms"):
            command_ticks({"duration_ms": value})
    for invalid in (
        {"type": "game_step_action", "id": "wait"},
        {"type": "other", "id": "wait", "duration_ms": 200},
        {"type": "game_step_action", "id": "", "duration_ms": 200},
    ):
        with pytest.raises(ValueError):
            command_ticks(invalid)
    assert [
        command_ticks({"duration_ms": v}) for v in (1, 20, 25, 75, 125, 208.75, 10000)
    ] == [1, 1, 2, 5, 7, 13, 600]


def test_inventory():
    trace = load()
    report = read(ROOT / "comparison.json")
    assert set(trace["games"]) == set(GAMES) == set(report["games"])
    assert report["trace_sha256"] == sha(ROOT / "trace.json.gz")
    assert report["failed_rows"] == 0


@pytest.mark.parametrize("game", GAMES)
def test_native_trace(game):
    trace = load()
    run = trace["games"][game]
    assert run["actions"] == list(commands(game))
    result = check(game, run, trace["seed"])
    assert not result["failures"]
    assert result["ticks"] == [0, 1, 2, 3, 5, 10, 17, 30, 42, 642]
    assert read(ROOT / "comparison.json")["games"][game] == result
    adapter = Episode("player1/" + game)
    start = adapter.reset()
    with pytest.raises(ValueError):
        adapter.step({"duration_ms": False})
    assert adapter.count == 0 and adapter.state == start
    default = adapter.step({})
    adapter.reset()
    assert (
        adapter.step({"type": "game_step_action", "id": "wait", "duration_ms": 200})
        == default
    )
