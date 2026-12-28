"""Prepare one bounded sensor-only replay, after verifying its staged CPU equivalent."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from playgrad.files import read, sha, write
from playgrad.levels import Level
from scripts import modal_run
from scripts import sensor_alignment as audit
from scripts.bench_plan import FILES
from scripts.layers_worker import require

CACHE = Path("runs/cache-families")
REPORT = Path("reports/ray-layers/layers.json")
CHECK = "sensor-layers"
TASK = "kinetix-74"


def validate_cpu(report):
    stats = report["results"]["source_layers"]["all"]
    require(
        report["levels"] == 74
        and report["poses"] == 666
        and stats["expected"] == 2016
        and stats["both"] == stats["original_visible"] == stats["sensor_visible"] == 2012
        and stats["outside"] == stats["visibility_disagreements"] == 0
        and stats["p95"] <= 0.01
        and all(sha(path) == expected for path, expected in report["sha256"].items()),
        "stale or failing source-layer report",
    )


def inputs(bundle):
    report = read(REPORT)
    validate_cpu(report)
    archives, scenes, poses = {}, {}, {}
    with np.load(audit.DEST / "native.npz", allow_pickle=False) as native:
        for name, row in sorted(audit.catalog().items()):
            path, info = audit.source(name, row)
            archives[name] = [row["run"], sha(path / "mixed.png"), sha(path / "family.json")]
            ids, records = audit.poses(name, info)
            np.testing.assert_array_equal(records, native[name + "-poses"])
            level = Level(name)
            np.testing.assert_array_equal(ids, list(level.slots))
            require(
                hashlib.sha256(level.xml.encode()).hexdigest() == info["model"]["xml_sha256"],
                "model drift",
            )
            poses[name] = records
            scenes[name] = level.scene
    write(bundle / "scenes.json", scenes)
    np.savez(bundle / "poses.npz", **poses)
    libraries = read(audit.DEVICE / next(iter(archives.values()))[0] / "cache.json")
    (library,) = [k for k in libraries if k.startswith("libdk_rays_jax_")]
    spec = {
        "task": TASK,
        "check": CHECK,
        "gpu": "L4",
        "frames": sum(map(len, poses.values())),
        "source_layers": True,
        "library": library,
        "sha256": libraries[library],
        "launcher": sha("scripts/modal_run.py"),
        "engine_py": sha("playgrad/engine.py"),
        "audit": sha(REPORT),
        "archives": archives,
        "expected": report["source_layers_rgb_sha256"],
        "scenes": sha(bundle / "scenes.json"),
        "poses": sha(bundle / "poses.npz"),
    }
    modal_run.check_layers(spec)
    write(bundle / "official.json", spec)
    return spec


def preflight_receipt(bundle, output, spec):
    terminal = read(output / "terminal.json")
    result = read(output / "evaluation.json")
    require(
        terminal["status"] == "completed"
        and terminal["returncode"] == 0
        and result["backend"] == "raycore_cpu"
        and result["source_layers"] is True
        and result["official"] == sha(bundle / "official.json")
        and result["worker"] == sha(bundle / "scripts/gpu_worker.py")
        and result["cache"] == spec["sha256"]
        and result["poses"] == spec["poses"]
        and result["engine_py"] == spec["engine_py"]
        and result["frames"] == 666
        and result["different_from_cpu"] == []
        and result["frames_sha256"] == sha(output / "frames.npz"),
        "invalid supervised CPU output",
    )
    with np.load(output / "frames.npz", allow_pickle=False) as frames:
        require(
            len(frames.files) == 74 and set(frames.files) == set(spec["expected"]),
            "partial RGB archive",
        )
        for name in frames.files:
            data = frames[name]
            require(
                data.shape == (9, 125, 125, 3)
                and data.dtype == np.uint8
                and hashlib.sha256(data.tobytes()).hexdigest()
                == result["rgb"][name]
                == spec["expected"][name],
                f"CPU replay drift for {name}",
            )
    return {**result, "status": terminal["status"], "returncode": terminal["returncode"]}


def package(target):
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
    sources["scripts/gpu_worker.py"] = Path("scripts/layers_worker.py")
    for name, src in sources.items():
        require(not src.is_symlink(), name)
        (bundle / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, bundle / name)
    spec = inputs(bundle)
    job = {
        "check": CHECK,
        "engine": "candidate",
        "task": TASK,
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
    (library,) = modal_run.verified_inputs(bundle, CACHE, job)
    with TemporaryDirectory() as cache:
        shutil.copyfile(library, Path(cache) / library.name)
        subprocess.run(
            [sys.executable, "scripts/gpu_worker.py", "--cpu", "../cpu"],
            cwd=bundle,
            check=True,
            timeout=250,
            env={
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "JAX_PLATFORMS": "cpu",
                "DK_CACHE_DIR": cache,
                "PYTHONPATH": f"{bundle.resolve()}:/work/upstream/NablaEngine/src",
            },
        )
    write(bundle / "preflight.json", preflight_receipt(bundle, target / "cpu", spec))
    files = {
        name: sha(bundle / name)
        for name in (*sources, "scenes.json", "poses.npz", "official.json", "preflight.json")
    }
    manifest = {
        "files": files,
        "base_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "levels": [],
        "official": spec,
        "source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
    }
    write(bundle / "bundle.json", manifest)
    plan = {
        "provider": "modal",
        "dry_run": True,
        "jobs": [job],
        **manifest,
        "bundle_sha256": sha(bundle / "bundle.json"),
    }
    modal_run.verify(bundle, plan)
    write(target / "plan.json", plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    print(package(parser.parse_args().target)["jobs"])
