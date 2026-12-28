"""Replay the paired diagnostic offline, including its independent CPU reference."""

import numpy as np
import pytest

from playgrad.files import read
from scripts.box_report import DEST, INPUTS, collect, matched


def test_controls_must_match_exactly():
    saved = {name: np.zeros(2) for name in INPUTS}
    for name in INPUTS:
        with pytest.raises(AssertionError, match="different " + name):
            matched(saved, {**saved, name: np.array([0, 1.0e-7])})


def test_device_comparison_rebuilds():
    result = collect()
    archived = read(DEST / "gpu.json")
    for name, row in result["levels"].items():
        for key in ("default", "primitive"):
            measured = row[key].pop("vs_stock_mujoco_at_1")
            expected = archived["levels"][name][key].pop("vs_stock_mujoco_at_1")
            assert measured.pop("ad_vs_mujoco_fd") == pytest.approx(expected.pop("ad_vs_mujoco_fd"))
            assert measured == pytest.approx(expected)
            assert not row[key]["warnings"]
        for label, paired in row["paired_agreement"].items():
            stock = row["default"]["windows"][label]
            variant = row["primitive"]["windows"][label]
            assert sum(paired.values()) == stock["samples"] == variant["samples"] == 400
            assert paired["both"] + paired["default_only"] == stock["agreement"]
            assert paired["both"] + paired["primitive_only"] == variant["agreement"]
        assert row["primitive"]["windows"]["selected_velocity_1"]["numeric_gate"] == 4
        assert row["primitive"]["windows"]["native_score_1"]["numeric_gate"] == 0
        assert row["primitive"]["windows"]["selected_velocity_16"]["stable_disagreement"] > 0
    assert result == archived
