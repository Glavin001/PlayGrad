"""Seal the corrected lorry camera validation and run the staged CPU preflight."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from playgrad.files import read, sha, write
from playgrad.levels import Level
from scripts import modal_run
from scripts import sensor_alignment as audit
from scripts.bench_plan import FILES
from scripts.sensor_worker import require

NAME = "l/h6_lorry"
RUN = "kinetix-check-07"
CACHE = Path("runs/cache-families")
CHECK = "sensor-replay"


def package(target):
    row = audit.catalog()[NAME]
    require(row["run"] == RUN, "unexpected source")
    path, record = audit.source(NAME, row)
    comparison = read(audit.DEST / "floor-last/comparison.json")
    require(
        comparison["engine_py_sha256"] == read(audit.DEST / "floor-last/preflight.json")["official"]["engine_py"]
        and comparison["source"] == sha(audit.DEST / "alignment.json"),
        "stale camera comparison",
    )
    level = Level(NAME)
    ids, poses = audit.poses(NAME, record)
    np.testing.assert_array_equal(ids, list(level.slots))
    require(
        hashlib.sha256(level.xml.encode()).hexdigest() == record["model"]["xml_sha256"],
        "model drift",
    )
    source = audit.DEVICE / RUN
    libraries = read(source / "cache.json")
    (library,) = [k for k in libraries if k.startswith("libdk_rays_jax_")]
    with Image.open(path / "mixed.png") as strip:
        archived = np.stack(np.split(np.asarray(strip.convert("RGB")), 9, axis=1))
    cast = audit.host_cast()
    np.testing.assert_array_equal(audit.replay(level, poses, cast), archived)
    expected = audit.replay(level, poses, cast, corrected=True)
    delta = (expected != archived).any(-1)
    require(
        delta.sum((1, 2)).tolist() == comparison["changed_pixels_from_archive"][NAME] == [308] * 9
        and (archived[delta] == [255, 101, 94]).all()
        and (expected[delta] == [78, 154, 255]).all(),
        "unexpected corrected role masks",
    )
    # Source-layer support was added after the first floor-last receipt.
    # Confirm both exact historical frame sets before packing the current code.
    np.testing.assert_array_equal(
        expected,
        np.stack(np.split(np.asarray(Image.open(audit.DEVICE / "sensor-lorry-001/mixed.png").convert("RGB")), 9, axis=1)),
    )
    bundle = target / "bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    sources = {
        name: Path(name)
        for name in (
            *FILES,
            "playgrad/engine.py",
            "playgrad/levels.py",
            "playgrad/physics.py",
            "playgrad/overlaps.py",
            "scripts/sensor_alignment.py",
            "notices/Kinetix.txt",
        )
        if name not in ("scripts/official_nabla.py", "scripts/bench_compile.py")
    }
    sources["scripts/gpu_worker.py"] = Path("scripts/sensor_worker.py")
    for name, src in sources.items():
        require(not src.is_symlink(), name)
        (bundle / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, bundle / name)
    write(bundle / "scene.json", level.scene)
    np.save(bundle / "poses.npy", poses)
    np.save(bundle / "expected.npy", expected)
    spec = {
        "task": NAME,
        "check": CHECK,
        "gpu": "L4",
        "frames": len(poses),
        "source_run": RUN,
        "floor_last": True,
        "library": library,
        "sha256": libraries[library],
        "launcher": sha("scripts/modal_run.py"),
        "engine_py": sha("playgrad/engine.py"),
        "strip_sha256": sha(path / "mixed.png"),
        "archive": sha(path / "family.json"),
        "expected": sha(bundle / "expected.npy"),
        "scene": sha(bundle / "scene.json"),
        "poses": sha(bundle / "poses.npy"),
    }
    write(bundle / "official.json", spec)
    files = {
        name: sha(bundle / name)
        for name in (*sources, "scene.json", "poses.npy", "expected.npy", "official.json")
    }
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "files": files,
        "base_revision": revision,
        "levels": [],
        "official": spec,
        "source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
    }
    write(bundle / "bundle.json", manifest)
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
        "bundle_sha256": sha(bundle / "bundle.json"),
    }
    modal_run.verify(bundle, plan)
    modal_run.verified_inputs(bundle, CACHE, job)
    subprocess.run(
        [sys.executable, "scripts/gpu_worker.py", "--cpu", "../cpu"],
        cwd=bundle,
        check=True,
        timeout=60,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "JAX_PLATFORMS": "cpu",
            "PYTHONPATH": f"{bundle.resolve()}:/work/upstream/NablaEngine/src",
        },
    )
    require(read(target / "cpu/sensor.json")["goal_pixels"] == [308] * 9, "invalid CPU preflight")
    require(read(target / "cpu/terminal.json")["status"] == "completed"
            and read(target / "cpu/sensor.json") == read(target / "cpu/evaluation.json"),
            "sensor output failed supervisor validation")
    modal_run.verify(bundle, plan)
    write(target / "plan.json", plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    print(package(parser.parse_args().target)["jobs"])
