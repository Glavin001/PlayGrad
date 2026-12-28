"""No training or new evaluation. Recheck all archived numerical evidence on CPU."""

import pytest

from scripts import bench_results as audit


def test_rebuild_and_verify_counts(tmp_path):
    report = audit.generate(tmp_path)
    for name in ("results.json", "results.md"):
        assert (tmp_path / name).read_bytes() == (audit.OUT / name).read_bytes()
    assert len(report["runs"]) == 3
    for row in report["runs"]:
        assert row["optimizer_counts"] == {
            "opt_actor": 0,
            "opt_targets": 195312,
            "opt_critic": 488280,
        }
        assert row["training_transitions"] == 24414 * 4096
        assert row["training_transitions"] - row["last_log_transitions"] == 13 * 4096
        assert row["gradient_updates_logged"] == 24401
        assert row["nonfinite_target_rows_logged"] == 0
        assert row["nominal_final"]["update"] == 24414
        assert row["nominal_best"]["update"] < 24414
        assert row["nominal_best"]["return"] == max(v for _, v in row["nominal_curve"])
        assert row["seconds"]["trainer"] < row["seconds"]["supervised"] < 600
        assert row["original_final"]["warnings"] == ["overflow encountered in exp"]
        assert row["original_final"]["finite_outputs"] == {"act": 10000, "targets": 10000}
    dense, sparse, run = report["runs"]
    assert [x["release_nominal_seed0"] for x in report["runs"]] == [881.5, None, 928.7]
    assert dense["original_final"]["mean"] == pytest.approx(881.441554)
    assert run["original_final"]["mean"] == pytest.approx(916.400203)
    assert sparse["paper_table_26"]["fixed_mean_sd"] == [0, None]
    assert sparse["paper_table_26"]["tuned_mean_sd"] == [675, 139]
    assert sparse["original_final"]["mean"] == 751.5
    assert sparse["converted_preview_original"] == 767.0
    curve = dict(sparse["nominal_curve"])
    assert [u for u, v in curve.items() if v == 0] == [
        *range(1220, 8541, 1220),
        10980,
        13420,
        14640,
    ]
    assert all(v > 0 for u, v in curve.items() if u >= 15860)


@pytest.mark.parametrize("key", ["returns", "provenance", "seed", "finite_outputs"])
def test_reject_inconsistent_original_scores(key):
    folder = audit.REPORTS / "official/results/bench-sparse-001"
    score = audit.read(folder / "original.json")
    verified = audit.read(folder / "verified.json")
    if key == "returns":
        score[key][0] += 1
    elif key == "provenance":
        score[key]["checkpoint_sha256"] = "different"
    elif key == "seed":
        score[key] = 1
    else:
        score[key]["targets"] -= 1
    with pytest.raises(ValueError):
        audit.check_original(verified["task"], score, verified, folder)
