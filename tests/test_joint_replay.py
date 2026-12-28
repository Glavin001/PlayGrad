"""Offline evidence and error cases for the paired jointed solver comparison."""

from pathlib import Path

import pytest

from playgrad.files import read
from scripts.joint_report import derivatives
from scripts.modal_run import check_joint_source, reserve


@pytest.mark.parametrize("label", ["wheel", "arm"])
def test_joint_cpu_receipt(label):
    folder = Path("reports/official/jointed-rules") / f"joint-{label}-001"
    gradients = read(folder / "gradients.json")
    assert read(folder / "preflight.json")["status"] == "completed"
    assert gradients["finite"] and gradients["disconnected_peak"] == 0
    assert gradients["backend"] == "cpu_free_step_numerical_diagnostic"
    assert read(folder / "speed.json")["worlds"] == 512
    for name in ("score", "velocity"):
        result = derivatives(gradients, name)
        assert result["samples"] == 22 * len(gradients["active"])
        assert result["stable"] >= result["agreement"] > 0
    for r in gradients["rows"]:
        if r["lane"] == 0 and r["binding"] == 0:
            r["contact_switches"] = [2]
    assert derivatives(gradients, "score")["selected"][0]["scale"] is None
    assert derivatives(gradients, "velocity")["selected"][0]["scale"] is not None


def test_replay_provenance_and_reservation(tmp_path):
    ledger = Path("reports/modal")
    for label in ("wheel", "arm"):
        name = f"joint-{label}-001"
        plan = read(ledger / name / "reservation.json")["plan"]
        check_joint_source(ledger, plan)
        source = plan["official"]["source"]
        prior = tmp_path / source
        prior.mkdir()
        for key in ("receipt", "reservation", "cache"):
            file = key + ".json"
            (prior / file).write_bytes((ledger / source / file).read_bytes())
        reserve(tmp_path, name, plan, 30)
        with pytest.raises(RuntimeError, match="Duplicate"):
            reserve(tmp_path, name + "-second", plan, 30)
        plan["official"]["checks"][0]["actor"] = "wrong"
        with pytest.raises(ValueError, match="Invalid joint actor"):
            check_joint_source(ledger, plan)


@pytest.mark.parametrize("label", ["wheel", "arm"])
def test_device_evidence_recomputes(label):
    from scripts.joint_report import audit

    name = f"joint-{label}-001"
    expected = read(Path("reports/official/jointed-rules") / name / "audit.json")
    result = audit(Path("reports/modal") / name)
    assert result == expected
    for mode in ("open", "closed"):
        row = result["coupled"]["summary"][mode]
        assert row["completed"] == 22 and row["different_outcomes"] == []
        assert row["goals"] == result["original_goals"]
    assert result["coupled"]["final"] == result["coupled"]["native_final"] == "timeout"
    assert result["coupled"]["scaled_seconds"] > 600
