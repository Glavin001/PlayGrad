"""Offline checks of the archived, sensor-only all-level replay."""

import pytest

from playgrad.files import read, write
from scripts import layers_plan, modal_run


@pytest.fixture(scope="module")
def spec(tmp_path_factory):
    return layers_plan.inputs(tmp_path_factory.mktemp("bundle"))


def test_recordings_and_preceding_reservation(spec, tmp_path):
    plan = {"official": spec, "jobs": [{"check": layers_plan.CHECK, "task": layers_plan.TASK}]}
    # Present only source receipts for the preflight, independent of the live
    # ledger, which now also includes the completed source-layer replay.
    for run in {entry[0] for entry in spec["archives"].values()}:
        (tmp_path / run).symlink_to((layers_plan.audit.DEVICE / run).resolve(), target_is_directory=True)
    modal_run.check_layer_sources(tmp_path, plan)
    with pytest.raises(RuntimeError, match="Duplicate source-layer"):
        modal_run.check_layer_sources(layers_plan.audit.DEVICE, plan)
    write(tmp_path / "earlier/reservation.json", {"plan": plan})
    with pytest.raises(RuntimeError, match="Duplicate source-layer"):
        modal_run.reserve(tmp_path, "again", plan, 2.0)
    assert not (tmp_path / "again").exists()
    write(tmp_path / "official.json", {**spec, "library": "unused.so"})
    with pytest.raises(ValueError, match="Wrong archived ray"):
        modal_run.verified_inputs(tmp_path, tmp_path, plan["jobs"][0])


@pytest.mark.parametrize(
    "patch",
    [
        {"source_layers": False},
        {"archives": {}},
        {"poses": "modified"},
        {"expected": {}},
        {"frames": 665},
        {"check": "sensor-replay"},
    ],
)
def test_frozen_index(spec, patch):
    with pytest.raises(ValueError, match="666"):
        modal_run.check_layers({**spec, **patch})


def test_failed_preflight_and_stale_evidence(spec, tmp_path):
    write(tmp_path / "terminal.json", {"status": "failed", "returncode": 0})
    write(tmp_path / "evaluation.json", {"frames": 666})
    with pytest.raises(ValueError, match="supervised CPU"):
        layers_plan.preflight_receipt(tmp_path, tmp_path, spec)
    report = read(layers_plan.REPORT)
    report["results"]["source_layers"]["all"]["outside"] = 1
    with pytest.raises(ValueError, match="failing"):
        layers_plan.validate_cpu(report)
