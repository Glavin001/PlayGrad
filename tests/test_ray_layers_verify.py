"""Reject incomplete or inconsistent outputs before accepting any reported device measurement."""

from hashlib import sha256

import numpy as np
import pytest

from playgrad.files import sha, write
from scripts.ray_layers_verify import checked_frame, compare, receipt


def fixture_files(folder, section, change):
    # Isolated envelope validation only. An empty payload is never a real frame archive.
    (folder / "frames.npz").write_bytes(b"")
    evaluation = {
        "backend": "nabla_cuda",
        "device": "NVIDIA L4",
        "engine": "1.1.0",
        "source_layers": True,
        "frames": 666,
        "frames_sha256": sha(folder / "frames.npz"),
    }
    terminal = {"status": "completed", "returncode": 0, "elapsed_seconds": 5}
    meta = {
        "gpu": "L4",
        "seconds": 6,
        "status": "completed",
        "returncode": 0,
        "protocol_violation": False,
    }
    {"receipt": meta, "terminal": terminal, "evaluation": evaluation}[section].update(
        change
    )
    write(folder / "terminal.json", terminal)
    write(folder / "evaluation.json", evaluation)
    meta["hashes"] = {
        name: sha(folder / name)
        for name in ("evaluation.json", "terminal.json", "frames.npz")
    }
    write(folder / "receipt.json", meta)


@pytest.mark.parametrize(
    "section,change",
    [
        ("receipt", {"status": "failed"}),
        ("receipt", {"protocol_violation": True}),
        ("receipt", {"seconds": 601}),
        ("receipt", {"returncode": 1}),
        ("receipt", {"gpu": "L40S"}),
        ("terminal", {"status": "timeout"}),
        ("terminal", {"returncode": -9}),
        ("terminal", {"elapsed_seconds": 576}),
        ("evaluation", {"source_layers": False}),
        ("evaluation", {"device": "cpu"}),
        ("evaluation", {"backend": "raycore_cpu"}),
        ("evaluation", {"frames": 665}),
        ("evaluation", {"frames_sha256": "stale"}),
        ("evaluation", {"engine": "1.0.5"}),
    ],
)
def test_invalid_receipt_never_publishes(tmp_path, section, change):
    fixture_files(tmp_path, section, change)
    with pytest.raises(ValueError):
        compare(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_missing_receipt_and_post_run_changes(tmp_path):
    with pytest.raises(FileNotFoundError):
        receipt(tmp_path)
    fixture_files(tmp_path, "receipt", {})
    assert receipt(tmp_path)["frames"] == 666
    (tmp_path / "frames.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="receipt file mismatch"):
        receipt(tmp_path)


def test_exact_pixels_and_shape():
    frames = np.zeros((9, 125, 125, 3), np.uint8)
    fingerprint = sha256(frames.tobytes()).hexdigest()
    assert checked_frame(frames, fingerprint) is frames
    for bad in [frames.reshape(125, 125, 9, 3), frames.view(np.int8), frames[1:]]:
        with pytest.raises(ValueError):
            checked_frame(bad, fingerprint)
    frames[8, -1, -1, -1] = 1
    with pytest.raises(ValueError):
        checked_frame(frames, fingerprint)


def test_archived_device_measurement(tmp_path):
    from pathlib import Path

    from playgrad.files import read

    archive = Path("reports/modal/layers-001")
    evidence = Path("reports/ray-layers/device")
    for name, digest in read(archive / "receipt.json")["hashes"].items():
        assert sha(archive / name) == digest
    report = compare(archive, tmp_path / "device")
    assert report == read(evidence / "comparison.json")
    assert sha(tmp_path / "device/landmarks.csv") == sha(evidence / "landmarks.csv")
    assert report["all"]["outside"] == report["all"]["visibility_disagreements"] == 0
    assert report["all"]["both"] == 2012
    assert report["frames_identical_to_cpu"] == 665
    assert report["different_pixels_from_cpu_by_step"] == {
        "l/h0_angrybirds": [2] + [0] * 8
    }
    assert [(r["role"], r["step"]) for r in report["exceptions"]] == [
        ("player", t) for t in range(5, 9)
    ]


def test_modifying_the_camera_plan_invalidates_the_measurements():
    from pathlib import Path

    from playgrad.files import read
    from scripts.ray_layers_verify import LOCK, plan_for

    archive = Path("reports/modal/layers-001")
    plan = read(archive / "reservation.json")["plan"]
    plan["official"]["poses"] = "other"
    with pytest.raises(ValueError, match="camera plan"):
        plan_for(plan, receipt(archive), read(LOCK))
