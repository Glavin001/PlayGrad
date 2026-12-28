"""Offline sealed CPU/GPU probes for the same two Half Cheetah control streams."""

import argparse
import json
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

from playgrad.files import read, sha, write
from scripts.bench_plan import FILES
from scripts.half_cheetah_primitive import CACHE, NAMES, STAGED, validate
from scripts.modal_run import RATE, RESERVE, verified_inputs, verify
from scripts.official_nabla import require

CHECK = "box-windows"
TASK = "half-cheetah"


def package(target):
    from playgrad.families import model_info

    sources = {
        n: Path(n)
        for n in (
            *FILES,
            "scripts/half_cheetah_primitive.py",
            "scripts/windows.py",
            "scripts/families_gpu.py",
            "playgrad/families.py",
            "playgrad/levels.py",
            "playgrad/engine.py",
            "playgrad/physics.py",
            "playgrad/overlaps.py",
            "playgrad/windows.py",
            "notices/Kinetix.txt",
        )
    }
    sources["scripts/gpu_worker.py"] = Path("scripts/box_windows.py")
    libs = {}
    models = {}
    for name in NAMES:
        folder = STAGED / name
        manifest = read(folder / "manifest.json")
        level, case, info = validate(folder)
        build = read(CACHE / name / "family.json")
        previous = read(Path("reports/modal/kinetix-check-fd/levels") / name / "windows.json")
        stock = Path("runs/families") / name
        require(
            sha(stock / "manifest.json") == manifest["original"] == previous["manifest"]
            and sha(stock / "case.json")
            == sha(folder / "case.json")
            == read(stock / "manifest.json")["files"]["case.json"],
            "original commands or package changed",
        )
        require(
            name == build["level"] == case["level"]
            and info == model_info(level) == build["model"]
            and sha(folder / "manifest.json") == build["manifest_sha256"]
            and build["completed"]
            and build["actual_backend"] == "nvcc"
            and info["target"]["engine"] == "1.1.0",
            "invalid build",
        )
        key = build["library"]["key"]
        library = build["library"]["library"]
        require(
            library == f"libdk_g1_sm_89_{key}.so" and build["sha256"] == sha(CACHE / library),
            "wrong cache",
        )
        libs[library] = build["sha256"]
        models[name] = {
            "manifest_sha256": build["manifest_sha256"],
            "signature": info["library_signature"],
        }
        for filename in ("case.json", "manifest.json", "model.xml"):
            path = folder / filename
            sources[str(path)] = path
    require(
        len(libs) == 1 and len({v["signature"] for v in models.values()}) == 1,
        "physics should be shared",
    )
    bundle = target / "bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    spec = {
        "check": CHECK,
        "task": TASK,
        "gpu": "L4",
        "libraries": libs,
        "key": key,
        "launcher": sha("scripts/modal_run.py"),
        "models": models,
    }
    for name, src in sources.items():
        require(not src.is_symlink(), name)
        (bundle / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, bundle / name)
    write(bundle / "official.json", spec)
    files = {name: sha(bundle / name) for name in (*sources, "official.json")}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "files": files,
        "base_revision": revision,
        "levels": [],
        "official": spec,
        "source_sha256": sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
    }
    write(bundle / "bundle.json", manifest)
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
        "reservation_usd": RESERVE,
        "projected_usd": round(600 * RATE, 6),
    }
    plan = {
        "provider": "modal",
        "dry_run": True,
        "jobs": [job],
        **manifest,
        "bundle_sha256": sha(bundle / "bundle.json"),
    }
    verify(bundle, plan)
    verified_inputs(bundle, CACHE, job)
    write(target / "plan.json", plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    print(package(parser.parse_args().target)["jobs"])
