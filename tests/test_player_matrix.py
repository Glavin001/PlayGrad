"""Offline regression checks against compact, pinned Chromium captures."""

from collections import Counter
from pathlib import Path

import pytest

from playgrad.files import read
from reference import player_matrix as capture
from scripts import player_matrix as matrix

REPORT = Path("reports/player_matrix.json")


def test_exact_source_inventory_and_counts():
    ids = [
        f"player1/{game['game_id']}" for game in read("locks/inventory.json")["player1"]
    ]
    summary = read(REPORT)
    assert len(ids) == len(matrix.TASKS) == len(summary["tasks"]) == 16
    assert set(ids) == set(matrix.TASKS) == set(summary["tasks"])
    assert summary["passed"] == summary["total"] == summary["expected"] == 512
    assert (
        summary["steps"]
        == sum(row["steps"] for row in summary["tasks"].values())
        == 2615
    )
    assert len(set(capture.SEEDS)) == len(capture.MODES) == 32
    assert Counter(capture.MODES) == summary["modes"]
    assert set(capture.MODES) == {
        "scripted",
        "idle",
        "repeat",
        "edge",
        "adverse",
        "mixed",
        "random",
    }


@pytest.mark.parametrize("task", matrix.TASKS)
def test_browser_and_port(task):
    episodes, signature = matrix.load(task, capture.DEFAULT)
    recorded = read(REPORT)["tasks"][task]
    assert signature == recorded["reference_sha256"]
    for ep in episodes:
        assert "error" not in ep
        assert ep["actions"]
        assert all(a["duration_ms"] == 200 for a in ep["actions"])
        if ep["kind"] != "scripted":
            assert ep["actions"] == capture.commands(
                task.split("/")[1], ep["kind"], ep["seed"]
            )
        assert len(ep["rows"]) == 1 + len(ep["actions"]) or ep["rows"][-1]["terminated"]
    actual = matrix.evaluate(task)
    assert actual["failures"] == [], actual
    assert actual["passed"] == recorded["passed"] == 32
    assert actual["traces_with_reward"] == recorded["traces_with_reward"] > 0
    assert actual["steps"] == recorded["steps"]
    assert max(actual["max_errors"].values()) <= matrix.TOLERANCE


def test_first_difference_contains_minimal_prefix():
    task = "player1/base_3d_drive"
    ep = matrix.load(task, capture.DEFAULT)[0][-1]
    ep["rows"][3]["score"] += 1
    ep["rows"][4]["player"]["x"] -= 1
    result = matrix.replay(task, ep)
    assert result["steps"] == 5
    assert result["first"]["field"] == "score"
    assert result["first"]["step"] == 3
    assert result["first"]["actions"] == ep["actions"][:3]
    assert result["differences"] == {"score": 1, "player": 1}


def test_failed_capture_cannot_pass():
    task = "player1/base_3d_drive"
    ep = {"kind": "idle", "seed": 13, "error": "timeout", "actions": [], "rows": []}
    result = matrix.replay(task, ep)
    assert result["differences"] == {"exception": 1}
    assert result["first"]["step"] == 0
    assert "timeout" in result["first"]["error"]


def test_discrete_fields_are_exact_and_floats_still_report_errors():
    expected = {
        "entities": [{"id": 2}],
        "reward": 1.1,
        "score": 3.5,
        "terminated": False,
    }
    actual = {
        "entities": [{"id": 2.00000001}],
        "reward": 1.10000001,
        "score": 3.5002,
        "terminated": 0,
    }
    errors, issues = {}, {}
    matrix.compare(expected, actual, "", errors, issues)
    assert set(issues) == {"entities[0].id", "score", "terminated"}
    assert 0 < errors["reward"] < matrix.TOLERANCE
