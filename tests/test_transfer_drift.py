"""Audit saved CPU traces without invoking either simulator or allocating a device."""

import numpy as np

from playgrad.files import read, sha
from scripts import transfer_drift as drift


def test_saturation_counts_only_applied_bindings():
    actions = np.array([[-1, 1, 1, 1, -0.3, 1], [0, 1, 1, 1, 1, 1]], np.float32)
    np.testing.assert_array_equal(drift.applied(actions, [0, 4]), [[-1, 0], [0, 1]])
    assert drift.saturation(actions, [0, 4]) == {
        "bounds_hits_all_6": 10,
        "bounds_hits_active": 2,
        "applied_lower_hits": 2,
        "applied_upper_hits": 1,
        "negative_thrust_clipped": 1,
        "applied_sum": [-1, 1],
        "active_commands": 4,
    }


def test_incomplete_open_tape_does_not_count_as_terminal_or_score():
    row = {"update": 4, "nominal": 1.2, "original": {"outcome": "goal", "score": 1.2}}
    for mode in drift.MODES:
        row[mode] = {"outcome": "prefix", "score": 0.4}
    result = drift.summarize([row])["full_open"]
    assert result["event_disagreements"] == []
    assert result["attempted"] == 1 and result["prefixes"] == [4]
    assert result["completed"] == result["score_comparisons"] == 0
    assert result["mean_abs_nominal_delta"] is result["mean_abs_original_delta"] is None


def test_h4_recompute_all_scores_and_disagreements():
    job = "transfer-h4-001"
    level, _, scores, chosen = drift.rows(job)
    folder = drift.DEST / job
    audit = read(folder / "drift.json")
    assert audit["complete"] and level == audit["task"] == "s/h4_thrust_aim"
    assert audit["active"] == [4]
    checks = audit["checks"]
    assert [r["update"] for r in checks] == [*range(0, 24414, 1220), 24414]
    for row, checkpoint in zip(checks, chosen, strict=True):
        assert row["update"] == checkpoint["update"]
        assert row["actor"] == checkpoint["actor_sha256"]
        assert row["nominal"] == checkpoint["nominal_return"]
        assert row["fresh_reference_exact"] and row["max_same_state_observation_error"] == 0
        stem = f"{row['update']:06d}"
        saved = scores / stem / "native.npz"
        path = folder / f"{stem}.npz"
        assert row["trace_sha256"] == sha(path)
        assert row["original_sha256"] == sha(saved)
        with np.load(path) as archive:
            traces = dict(archive)
        assert all(np.isfinite(a).all() for a in traces.values())

        def extract(mode, traces=traces):
            tag = mode + "_"
            return {k.removeprefix(tag): v for k, v in traces.items() if k.startswith(tag)}

        original = extract("original")
        with np.load(saved) as tape:
            for key in tape.files:
                np.testing.assert_array_equal(original[key], tape[key])
        assert row["original_saturation"] == drift.saturation(original["actions"], [4])
        assert row["original"] == {key: checkpoint[key] for key in ("steps", "outcome", "score")}
        for mode in drift.MODES:
            trace = extract(mode)
            steps = row[mode]["steps"]
            assert len(trace["q"]) == len(trace["v"]) == steps + 1
            assert len(trace["observations"]) == len(trace["rewards"]) == steps
            if mode.endswith("_open"):
                np.testing.assert_array_equal(trace["actions"], original["actions"][:steps])
            np.testing.assert_array_equal(trace["actions"][0], original["actions"][0])
            assert row[mode] == drift.compare(
                original, trace, row[mode]["outcome"], [4], row["nominal"]
            )

    summary = drift.summarize(checks)
    assert audit["summary"] == summary
    assert all(
        r["attempted"] == r["completed"] == 22 and r["score_comparisons"] == 21
        for r in summary.values()
    )
    assert summary["full_open"]["event_disagreements"] == [3660]
    assert summary["full_closed"]["event_disagreements"] == [1220, 4880, 7320, 8540, 9760]
    assert not summary["planar_open"]["event_disagreements"]
    assert not summary["planar_closed"]["event_disagreements"]
    by_update = {r["update"]: r for r in checks}
    for u, first in [(4880, 9), (7320, 4), (8540, 2), (24414, 10)]:
        assert by_update[u]["full_closed"]["first_applied_difference"] == first
