"""Offline enforcement for the one-shot correction check. No live ledger or cloud access."""

from pathlib import Path

import numpy as np
import pytest

from playgrad.files import read, sha, write
from scripts import modal_run, sensor_alignment
from scripts.sensor_plan import CHECK, NAME, RUN


def test_only_recorded_lorry_and_ray_cache(tmp_path):
    origin = Path("reports/modal") / RUN
    cache = read(origin / "cache.json")
    (library,) = [k for k in cache if k.startswith("libdk_rays_jax_")]
    path = origin / "levels" / NAME
    for key in (
        "receipt.json",
        "cache.json",
        f"levels/{NAME}/mixed.png",
        f"levels/{NAME}/family.json",
    ):
        dest = tmp_path / RUN / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((origin / key).read_bytes())
    spec = {
        "source_run": RUN,
        "check": CHECK,
        "task": NAME,
        "library": library,
        "sha256": cache[library],
        "archive": sha(path / "family.json"),
        "strip_sha256": sha(path / "mixed.png"),
    }
    plan = {"official": spec, "jobs": [{"check": CHECK, "task": NAME}]}
    modal_run.check_sensor_source(tmp_path, plan)
    bad = {**plan, "official": {**spec, "archive": "changed"}}
    with pytest.raises(ValueError, match="source changed"):
        modal_run.check_sensor_source(tmp_path, bad)
    write(tmp_path / "official.json", {**spec, "library": "anything.so"})
    with pytest.raises(ValueError, match="ray library"):
        modal_run.verified_inputs(tmp_path, tmp_path, plan["jobs"][0])
    write(tmp_path / "first/reservation.json", {"plan": plan})
    with pytest.raises(RuntimeError, match="Duplicate sensor"):
        modal_run.reserve(tmp_path, "again", plan, 2.0)
    assert not (tmp_path / "again").exists()


def test_pose_pin_and_unsafe_job(tmp_path):
    row = sensor_alignment.catalog()[NAME]
    _, record = sensor_alignment.source(NAME, row)
    _, poses = sensor_alignment.poses(NAME, record)
    np.save(tmp_path / "poses.npy", poses)
    spec = {
        "source_run": RUN,
        "check": CHECK,
        "task": NAME,
        "frames": 9,
        "floor_last": True,
        "launcher": sha("scripts/modal_run.py"),
        "strip_sha256": row["camera_sha256"],
        "poses": sha(tmp_path / "poses.npy"),
    }
    write(tmp_path / "official.json", spec)
    files = {n: sha(tmp_path / n) for n in ("poses.npy", "official.json")}
    manifest = {
        "files": files,
        "base_revision": "test",
        "source_sha256": "test",
        "official": spec,
        "levels": [],
    }
    write(tmp_path / "bundle.json", manifest)
    job = {
        "check": CHECK,
        "engine": "candidate",
        "task": NAME,
        "gpu": "L4",
        "cpu": 4,
        "memory_mib": 16384,
        "max_calls": 1,
        "max_gpu_seconds": 600,
        "retries": 0,
        "timeout": 590,
        "startup_timeout": 120,
        "work_cutoff": 540,
        "publication_cutoff": 575,
        "reservation_usd": modal_run.RESERVE,
        "projected_usd": round(600 * modal_run.RATE, 6),
    }
    plan = {
        "provider": "modal",
        "dry_run": True,
        "jobs": [job],
        **manifest,
        "bundle_sha256": sha(tmp_path / "bundle.json"),
    }
    assert modal_run.verify(tmp_path, plan) == job
    for unsafe in (
        {"engine": "control"},
        {"task": "other"},
        {"gpu": "L40S"},
        {"retries": 1},
        {"levels": [NAME]},
    ):
        with pytest.raises(ValueError):
            modal_run.verify(tmp_path, {**plan, "jobs": [{**job, **unsafe}]})
    manifest["official"]["poses"] = "new"
    write(tmp_path / "bundle.json", manifest)
    with pytest.raises(ValueError, match="recorded lorry"):
        modal_run.verify(tmp_path, {**plan, "bundle_sha256": sha(tmp_path / "bundle.json")})


def test_captured_sensor_and_separate_supervisor_repair():
    root = Path("reports/modal/sensor-lorry-001")
    receipt = read(root/"receipt.json")
    for name, expected in receipt["hashes"].items():
        assert sha(root/name) == expected
    assert receipt["status"] == "failed" and not receipt["protocol_violation"]
    terminal = read(root/"terminal.json")
    assert terminal["returncode"] == 0 and "evaluation.json" in terminal["error"]
    sensor = read(root/"sensor.json")
    assert sensor["device"] == "NVIDIA L4" and sensor["backend"] == "nabla_cuda"
    assert sensor["goal_pixels"] == [308]*9 and sensor["pixel_errors"] == [0]*9
    check = Path("reports/sensor-alignment/floor-last")
    preflight = read(check/"preflight.json")
    assert read(root/"reservation.json")["plan"]["bundle_sha256"] == preflight["bundle_sha256"]
    assert read(check/"supervised/terminal.json")["status"] == "completed"
    assert read(check/"supervised/evaluation.json") == preflight["cpu"]
    for key in ("poses", "expected", "engine", "frames", "sha256"):
        assert sensor[key] == preflight["cpu"][key]
    assert sensor["sha256"] == sha(root/"mixed.png")
