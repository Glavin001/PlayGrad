"""Offline native Player-1 replay checks and corruption tests."""

from pathlib import Path

import pytest

from playgrad.files import read
from reference import player_epoch as original

RUN = Path("reports/player-epoch")
TASK = "player1/base_2d_arcade_planar"


def test_paired_saved_panel():
    meta, logs = original.load(RUN)
    result = original.paired(RUN, RUN / "original", meta, logs)
    assert result == read(RUN / "original.json")
    assert result["passed"] and result["count"] == result["cold_replays_exact"] == 16
    assert result["episodes"] == result["json_suffixes_restored"] == 384
    assert result["native_terminations"] == 5 and result["port_time_limits"] == 379
    assert result["original_steps"] == result["port_steps"] == 6108
    assert result["max_return_gap"] <= original.TOLERANCE


def arcade():
    meta, logs = original.load(RUN, TASK)
    native = original.unpack(RUN / "original/base_2d_arcade_planar.json.gz")
    for i, (log, ep) in enumerate(zip(logs, native["episodes"], strict=True)):
        if ep["frames"][-1]["terminated"]:
            summary = meta["evaluation"][TASK][log["mode"]]["episodes"][i % 8]
            return log, summary, ep
    raise AssertionError("missing collision")


def test_command_and_end_checks():
    log, summary, ep = arcade()
    ok = original.replay(RUN, log, summary, ep)
    assert ok["matched"] and not ok["port_truncated"]
    ep["frames"][-1]["terminated"] = False
    mismatch = original.replay(RUN, log, summary, ep)
    assert not mismatch["end_match"] and not mismatch["matched"]
    ep["actions"][0]["duration_ms"] = 100
    with pytest.raises(ValueError, match="different commands"):
        original.replay(RUN, log, summary, ep)


def test_offsetting_rewards_still_fail():
    log, summary, ep = arcade()
    ep["frames"][1]["reward"] += 1
    ep["frames"][2]["reward"] -= 1
    bad = original.replay(RUN, log, summary, ep)
    assert bad["return_gap"] == 0 and not bad["matched"]
    assert bad["first_result"]["field"] == "reward"
    with pytest.raises(ValueError, match="task"):
        original.load(RUN, "kinetix/s/h2_one_wheel_car")
