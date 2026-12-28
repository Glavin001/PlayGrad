"""Recorded reset evidence must include every task, both sizes and every failure."""

from pathlib import Path

import numpy as np

from playgrad.files import read, sha
from scripts.render_metrics import pair, score_pairs, stats, ui

ROOT = Path("reports/render")


def test_observation_inventory():
    tasks = read(ROOT / "capture.json")
    inventory = read("locks/inventory.json")
    assert set(tasks) == {"kinetix/" + k for k in inventory["kinetix"]} | {
        "player1/" + r["game_id"] for r in inventory["player1"]
    }
    for task, record in tasks.items():
        assert record["metadata_invariant"]
        assert set(record["sha256"]) == {"native", "viewer", "rl", "training"}
        for k, digest in record["sha256"].items():
            assert sha(ROOT / k / (task + ".png")) == digest


def test_missing_detections_stay_separate():
    visible = stats(np.ones(4), np.ones(4))
    small = stats(np.ones(3), np.ones(3))
    metrics = score_pairs([pair(visible, visible, 1, 1), pair(visible, small, 1, 1)])
    assert metrics["both"] == 1 and metrics["expected"] == 2 and metrics["p95"] == 0
    data = read(ROOT / "landmarks.json")
    for name in ("full", "low"):
        rows = [r for scene in data["kinetix"].values() for r in scene[name]["anchors"]]
        assert len(rows) == 224
        for k, v in score_pairs(rows).items():
            assert data["summary"][name][k] == v
        assert data["summary"][name]["both"] == 224
        assert data["summary"][name]["p95"] < 0.01
    for key in ("full", "low"):
        assert data["player"]["3d_movement"][key]["error"] < 0.01


def test_ui_alignment():
    data = read(ROOT / "landmarks.json")
    assert data["player"]["2d_ui_crafting"]["ui"] == ui(ROOT)
    assert ui(ROOT)["center_hits"] == ui(ROOT)["exact"] == 47
    probes = read(ROOT / "crafting-probes.json")["cases"].values()
    assert sum(p["regions"] for p in probes if p["native_verified"]) == 640
    assert sum(p["regions"] for p in probes) == 2560


def test_four_platform_coins_at_both_scales():
    from scripts.render_metrics import arr, player
    imgs = {k:arr(ROOT/k/"player1/base_2d_platform.png") for k in ("native","viewer","rl","training")}
    result = player("2d_platform",imgs,ROOT)
    assert result == read(ROOT/"landmarks.json")["player"]["2d_platform"]
    for key in ("full","low"):
        assert len(result[key]["native"]) == len(result[key]["viewer"]) == 4
        assert max(result[key]["errors"]) < .01
