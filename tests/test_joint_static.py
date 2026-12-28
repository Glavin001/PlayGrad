"""Keep accounting and derivative checks tied to the original, cached jointed jobs."""

import copy
from pathlib import Path

import pytest

from playgrad.files import read, sha
from scripts.boundary_plan import compare_static
from scripts.modal_run import check_joint_source


@pytest.mark.parametrize("label", ("wheel", "arm"))
def test_static_requires_the_exact_coupled_run(label):
    ledger = Path("reports/modal")
    run = ledger / f"joint-{label}-001"
    plan = read(run / "reservation.json")["plan"]
    plan["jobs"][0]["check"] = "joint-static"
    spec = plan["official"]
    spec["check"] = "joint-static"
    spec.update(comparison=run.name, baseline_receipt=sha(run / "receipt.json"))
    del spec["models"]["stock"]
    check_joint_source(ledger, plan)
    for key in ("baseline_receipt", "comparison"):
        bad = copy.deepcopy(plan)
        bad["official"][key] = "bad"
        with pytest.raises(ValueError, match="comparison|reference"):
            check_joint_source(ledger, bad)
    bad = copy.deepcopy(plan)
    bad["files"]["playgrad/planar_kernels.py"] = "changed"
    with pytest.raises(ValueError, match="Inconsistent reference"):
        check_joint_source(ledger, bad)
    with pytest.raises(ValueError, match="probe drift"):
        compare_static(run / "coupled", run / "coupled")


@pytest.mark.parametrize("label,stable", (("wheel", 16), ("arm", 36)))
def test_specialized_solver_preserves_frozen_replays(label, stable):
    from scripts.joint_report import audit

    name = f"static-{label}-001"
    cpu = Path("reports/official/jointed-rules") / name
    gpu = Path("reports/modal") / name
    result = audit(gpu)
    assert result == read(cpu / "audit.json")
    assert read(cpu / "preflight.json")["comparison"]["window_speedup"] > 1
    comparison = result["schedule_comparison"]
    assert comparison["previous"] == f"joint-{label}-001"
    assert comparison["window_speedup"] > 1
    row = result["coupled"]
    assert row["native_final"] == row["final"] == "timeout"
    assert row["scaled_seconds"] > 600
    assert row["vjp_calls"] > 0 and not row["warnings"]
    for gradient in row["gradients"].values():
        assert gradient["stable"] == gradient["agreement"] == stable
        assert stable < gradient["samples"]
    for mode in ("open", "closed"):
        trace = comparison["traces"][mode]
        assert not trace["different_outcomes"] and not trace["different_lengths"]
        summary = row["summary"][mode]
        assert summary["completed"] == len(trace["rows"]) == 22
        assert summary["goals"] == result["original_goals"]
        assert not summary["different_outcomes"]
