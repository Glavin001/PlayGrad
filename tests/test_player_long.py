"""Evidence checks and small, targeted replays. Full matrix via scripts/player_long.py."""

import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from playgrad.files import read, sha
from playgrad.player_controls import CHANNELS
from reference.player_long import ARCADE, GAMES, HORIZON, OUT, SCALE, cases
from scripts.player_long import paired, replay, summarize

REPORT = Path("reports/player_long.json")


def load(game):
    path = OUT / (game + ".json.gz")
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.mark.parametrize("game", sorted(GAMES))
def test_long_inventory_and_statistics(game):
    summary = read(REPORT)["games"][game]
    path = OUT / (game + ".json.gz")
    capture = load(game)
    assert (capture["game"], capture["horizon"], capture["scale"]) == (game, 64, 1)
    assert sha(path) == summary["sha256"]
    assert capture["spec"] == summary["spec"]
    assert capture["spec"]["variant"] == GAMES[game]
    assert set(capture["spec"]["control_scales"]) == set(CHANNELS[game])
    assert capture["spec"]["native_end"] == (
        "obstacle_collision" if game == ARCADE else None
    )
    assert summary["draw_suppression_controls"] == (
        32 if game.startswith("base_3d_") else 0
    )
    pairs = json.loads(
        gzip.decompress(REPORT.with_suffix(".pairs.json.gz").read_bytes())
    )[game]
    assert len(capture["episodes"]) == len(pairs)
    for expected, ep, row in zip(
        cases(game, capture["spec"]), capture["episodes"], pairs, strict=True
    ):
        assert all(ep[k] == v for k, v in expected.items())
        assert "error" not in ep and "error" not in row
        assert (ep["seed"], ep["options"], ep["kind"]) == (
            row["seed"],
            row["options"],
            row["kind"],
        )
        assert row["steps"] == len(ep["rows"])
        assert row["diagnostic_baseline_only"] == ep["kind"].startswith("domain_")
    main = pairs[:100]
    assert len({row["seed"] for row in main}) == 100
    assert Counter(row["kind"] for row in main) == {
        "scripted": 20,
        "repeat": 12,
        "idle": 8,
        "random": 60,
    }
    assert all(row["truncated"] and row["steps"] == HORIZON for row in main)
    assert all(summary["default"][k] == v for k, v in summarize(main).items())
    assert (
        paired([(row["local"] - row["reference"]) / SCALE for row in main])
        == summary["default"]["return_gap"]
    )
    assert {
        r["options"]["difficulty"] for r in pairs if r["kind"] == "difficulty"
    } == set(range(2, capture["spec"]["max_difficulty"] + 1))
    for kind, stats in summary["variants"].items():
        assert summarize([r for r in pairs if r["kind"] == kind]) == stats


def test_native_and_wrapped_boundaries():
    data = load(ARCADE)
    hazards = [r for r in data["episodes"] if r["kind"] == "hazards"]
    assert len(hazards) == 32
    stopped = next(ep for ep in hazards if ep["rows"][-1][3])
    continuing = next(ep for ep in hazards if not ep["rows"][-1][3])
    for ep in (stopped, continuing):
        result = replay(ARCADE, ep)
        assert not set(result) & {"first", "final_difference", "error"}
        assert result["terminated"] == (ep is stopped)
        assert result["truncated"] == (ep is continuing)
    assert stopped["rows"][-1][4:] == ["obstacle_collision", "fail"]


@pytest.mark.parametrize(
    "game,seed",
    [
        ("base_2d_arcade_planar", 90043),
        ("base_2d_aim_arena", 90049),
        ("base_3d_drive", 90076),
        ("base_3d_combat_arena", 90031),
        ("base_3d_duel", 42),
        ("base_3d_melee_arena", 42),
    ],
)
def test_late_divergence_regressions(game, seed):
    ep = next(e for e in load(game)["episodes"] if e["seed"] == seed)
    result = replay(game, ep)
    assert not set(result) & {"first", "final_difference", "error"}, result


def test_score_drift_is_reported():
    game = "base_3d_drive_lane"
    ep = load(game)["episodes"][0]
    ep["rows"][40][2] += 1
    result = replay(game, ep)
    assert result["first"]["step"] == 41 and result["first"]["field"] == "reward"
    assert not summarize([result])["all_steps_matched"]


def test_default_and_supported_option_counts():
    summary = read(REPORT)
    assert (
        summary["passing_return_intervals"] == len(summary["games"]) == len(GAMES) == 16
    )
    primary = summary["totals"]["default"]
    assert primary["paired"] == primary["truncated"] == 1600
    assert primary["decisions"] == 102400
    extra = summary["totals"]["additional"]
    assert extra["paired"] == 105
    assert extra["native_terminals"] == extra["local_terminals"] == 21
    assert summary["totals"]["baseline_diagnostics"]["paired"] == 48
    for block in (primary, extra):
        assert (
            block["paired"]
            == block["matched_steps_and_rewards"]
            == block["matched_final_projection"]
        )
