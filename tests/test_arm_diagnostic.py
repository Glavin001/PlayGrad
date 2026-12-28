"""Validate archived evidence without running the physics check again."""

import numpy as np

from playgrad.files import read
from scripts import arm_diagnostic as arm


def test_archive_and_first_window_interventions():
    record = read(arm.OUT / "canonical.json")
    assert record["reference"] == arm.archive()
    assert record["restore"]["matching_leaves"] > 0
    for k, trial in record["swaps"].items():
        opening = record["reference"][k.split("_then_")[0]]
        np.testing.assert_array_equal(
            trial["commands"][:4], np.array(opening["opening"])[:, :2]
        )
        np.testing.assert_allclose(
            trial["scores"][:4], opening["first_scores"], atol=2e-6, rtol=0
        )
        assert trial["steps"] == len(trial["commands"]) == len(trial["scores"])
        assert trial["score"] == trial["scores"][-1]
        assert np.max(np.abs(trial["commands"])) <= 1
    solved = record["swaps"]["native_then_progress"]
    assert solved["event"] == 1 and solved["contacts"] == [[30, [[7, 5]]]]
    assert record["swaps"]["progress_then_native"]["event"] == 0
    for row in record["finite_differences"]:
        expected = [
            (p["score"] - m["score"]) / (2 * row["epsilon"])
            for p, m in zip(row["plus"], row["minus"], strict=True)
        ]
        assert expected == row["d_score_d_fraction"] and expected[0] == 0
        assert 0.027 < expected[-1] < 0.029


def test_training_tapes_and_final_outcomes():
    evidence = read(arm.OUT / "training.json")
    assert arm.describe() == evidence
    assert len(evidence["runs"]) == 6
    assert sum(x["goals"] for x in evidence["runs"]) == 5
    for row in evidence["runs"]:
        assert row["canonical_final"]["truncated"]
        assert (
            row["canonical_hazards"]
            + row["canonical_timeout"]
            + len(row["canonical_goals"])
            == 65
        )
