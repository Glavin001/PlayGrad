"""Check standalone Gym command semantics separately from Python binding identity."""

import pytest

from playgrad.files import read
from playgrad.player_episode import Episode
from reference.player_inputs import cmd
from scripts.player_inputs import ROOT
from scripts.player_standalone import compare


def test_standalone_panel():
    result = compare()
    assert result == read(ROOT / "standalone.json")
    assert result["accepted"] == result["commands"] == 393
    assert result["invalid_commands"] == 118
    assert result["categories"] == {
        "action_type": 16,
        "action_id": 16,
        "duration_ms": 64,
        "absolute_pointer_range": 16,
        "relative_pointer_range": 6,
    }
    assert result["failed_rows"] == result["validation_differences"] == 0
    assert (
        result["category_differences"]
        == result["reason_differences"]
        == result["state_differences"]
        == 0
    )
    assert result["exception_type_differences"] == 6
    for event in result["comparisons"]:
        assert event["same_class"] == (
            event["original_category"] != "relative_pointer_range"
        )


def test_lifecycle_precedes_action_validation():
    env = Episode("player1/base_2d_arcade_planar", max_decisions=1)
    for state in (
        None,
        {"terminated": True, "truncated": False},
        {"terminated": False, "truncated": True},
    ):
        env.state = state
        with pytest.raises(
            RuntimeError, match="^Reset the environment before stepping$"
        ) as error:
            env.step({"type": "wrong"})
        assert error.value.player1_code == "reset_required"
        assert env.state == state and env.count == 0
    env.reset()
    for invalid, code in (
        (None, "action_type"),
        ({"type": "wrong", "duration_ms": False}, "action_type"),
        (cmd("  ", ms=0), "action_id"),
        ({"type": "game_step_action", "id": "wait"}, "duration_ms"),
        (cmd(ms=False), "duration_ms"),
    ):
        with pytest.raises(ValueError) as error:
            env.step(invalid)
        assert error.value.player1_code == code
        assert env.count == 0
    assert env.step({})["truncated"]
