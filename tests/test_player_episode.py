"""CPU-only native event and training time-limit tests."""

from copy import deepcopy

import pytest

from playgrad import runtime
from playgrad.files import read
from playgrad.player_controls import CHANNELS
from playgrad.player_episode import Episode
from playgrad.twod import aim_arena


@pytest.mark.parametrize("task", [t for t in runtime.TASKS if t.startswith("player1/")])
def test_wrapper_clock_and_reset(task):
    adapter = Episode(task, 2)
    with pytest.raises(RuntimeError):
        adapter.step({})
    initial = adapter.reset(42)
    assert initial["ticks"] == 0
    after = adapter.step({})
    assert not after["truncated"] and not after["terminated"]
    final = adapter.step({})
    assert (
        final["truncated"]
        and not final["terminated"]
        and final["reason"] == "time_limit"
    )
    assert final["ticks"] == 24
    with pytest.raises(RuntimeError):
        adapter.step({})
    assert adapter.reset(42) == initial


def test_native_event_precedes_wrapper_limit():
    task = "player1/base_2d_arcade_planar"
    adapter = Episode(task, 9)
    adapter.reset(42, {"difficulty": 2})
    for key in ("d", "d", "d", "", "", "", "a", "a", "w"):
        final = adapter.step({"key_hold": key.split()})
    assert final["reason"] == "obstacle_collision" and final["score"] == 1
    assert final["ticks"] == 102
    assert final["terminated"] and not final["truncated"]
    with pytest.raises(RuntimeError):
        adapter.step({})
    adapter.reset()
    assert not adapter.step({})["terminated"]


def test_control_override_and_seeded_response():
    task = "player1/base_2d_drive_lane_collect"
    adapter = Episode(task)
    adapter.reset(42, {"control_move_scale": 0.9})
    assert adapter.step({"key_hold": ["d"]})["player"]["x"] == pytest.approx(631)
    opts = {"control_response_profile": "perturbed"}
    initial = adapter.reset(42, opts)
    assert adapter.reset(42, opts) == initial
    assert initial["control_response"] != adapter.reset(43, opts)["control_response"]
    assert initial["rng"] == adapter.reset(42)["rng"]
    assert set(CHANNELS) == {
        x["game_id"] for x in read("locks/inventory.json")["player1"]
    }
    for invalid in (
        {"control_jump_scale": 1},
        {"difficulty": 4},
        {"control_move_scale": 1.4},
        {"domain_scene_profile": "unknown"},
    ):
        with pytest.raises(ValueError):
            adapter.reset(42, invalid)
    with pytest.raises(ValueError):
        adapter.step({"duration_ms": 10001})


def test_overlap_fires_at_first_entity(monkeypatch):
    task = "player1/base_2d_aim_arena"
    state = runtime.reset(task)
    p = state["player"]
    actual = deepcopy(state)
    actual["enemies"] = actual["enemies"][:2]
    for e, x in zip(actual["enemies"], (14, -14)):
        e.update(x=p["x"] + x, y=p["y"])
    monkeypatch.setattr(aim_arena, "spawn", lambda *args: None)
    aim_arena.shoot(actual, None)
    assert actual["score"] == 1
    assert actual["enemies"][0]["id"] == state["enemies"][1]["id"]


def test_difficulty_supported_ranges():
    for task in runtime.TASKS:
        if not task.startswith("player1/"):
            continue
        maximum = (
            2 if task.endswith("arcade_planar") else 3 if "drive_lane" in task else 5
        )
        high = runtime.reset(task, difficulty=maximum)
        assert high["difficulty"] == maximum
        with pytest.raises(ValueError):
            runtime.reset(task, difficulty=maximum + 1)
