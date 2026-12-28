"""Package one partial transfer receipt, running the exact deploy path on CPU first.

In a two-core dev container, python -m scripts.frozen_plan transfer-walker-001
runs/frozen-walker. No Kinetix evaluation files are read. No cloud calls.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from playgrad.files import read, sha, write
from playgrad.supervisor import run
from scripts.bench_plan import FILES
from scripts.frozen_worker import CHECK, TASKS, cadence, verify_preflight
from scripts.modal_run import (
    RATES,
    RESERVE,
    check_frozen_source,
    verified_inputs,
    verify,
)
from scripts.official_nabla import REVISION, require

MODULES = (
    "scripts/boundary_compile.py",
    "scripts/boundary_replay.py",
    "scripts/contact_parity.py",
    "scripts/transfer_drift.py",
    "playgrad/engine.py",
    "playgrad/levels.py",
    "playgrad/physics.py",
    "playgrad/overlaps.py",
    "playgrad/observations.py",
    "playgrad/_kinetix_features.py",
    "locks/inventory.json",
    "notices/Kinetix.txt",
)


def source_files(src, task):
    receipt = read(src / "receipt.json")
    require(
        receipt["status"] == "timed_out"
        and not receipt["protocol_violation"]
        and "bench/DONE" not in receipt["hashes"]
        and not (src / "bench/DONE").exists(),
        "expected a timed-out training receipt",
    )
    hashes = receipt["hashes"]
    names = sorted(name for name in hashes if name.startswith("bench/ckpt/actor_"))
    updates = cadence(Path(name).name for name in names)
    require(
        names == [f"bench/ckpt/actor_{u:06d}.npz" for u in updates]
        and names == sorted(str(p.relative_to(src)) for p in (src / "bench/ckpt").glob("actor_*")),
        "unverified checkpoint sequence",
    )
    files = {}
    for name in (*names, "bench/policy_spec.json", "bench/eval_bench_nominal.json"):
        path = src / name
        require(
            path.resolve() == path.absolute() and sha(path) == hashes[name], "changed actor input"
        )
        files["actors/" + name[6:]] = path
    require(read(files["actors/policy_spec.json"])["task"]["env"] == task, "wrong policy task")
    return files, updates


def preflight(bundle, spec, inputs):
    """Exercise every saved actor and the supervisor with CPU MuJoCo only."""
    env = {
        "PLAYGRAD_CHECK": CHECK,
        "PLAYGRAD_ENGINE": "control",
        "JAX_PLATFORMS": "cpu",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(
            [
                str(bundle.resolve()),
                str(Path("upstream/NablaPO/src").resolve()),
                str(Path("upstream/NablaEngine/src").resolve()),
            ]
        ),
    }
    with TemporaryDirectory() as d, chdir(bundle), patch.dict(os.environ, env):
        out = Path(d) / "cpu"
        terminal = run([sys.executable, "scripts/gpu_worker.py", "--cpu-child", str(out)], out, 180)
        result = read(out / "evaluation.json")
        feedback = read(out / "feedback/result.json")
        require(
            result["feedback_sha256"] == sha(out / "feedback/result.json")
            and result["updates"] == spec["updates"]
            and result["runtime"]["engine"] == "mujoco_cpu"
            and result["selection"] == feedback["selection"]
            and result["inference_only"]
            and terminal == read(out / "terminal.json"),
            "CPU postflight mismatch",
        )
        for u, row in zip(spec["updates"], feedback["rows"], strict=True):
            require(
                row["actor"] == inputs[f"actors/ckpt/actor_{u:06d}.npz"]
                and row["trace"] == sha(out / f"feedback/{u:06d}.npz"),
                "wrong replay",
            )
        return {
            "inputs": inputs,
            "status": terminal["status"],
            "returncode": terminal["returncode"],
            "source": spec["source"],
            "finite": True,
            "updates": result["updates"],
            "selection": result["selection"],
            "runtime": result["runtime"],
        }


def package(source, target, cache=Path("runs/cache-transfer"), ledger=Path("runs/modal-ledger")):
    task = TASKS[source]
    src = ledger / source
    actors, updates = source_files(src, task)
    prior = read(src / "reservation.json")["plan"]
    original = prior["official"]
    build = read(cache / (task + ".json"))
    scene = f"upstream/Kinetix/kinetix/levels/{task}.json"
    require(
        build["scene"] == sha(scene) == read("locks/inventory.json")["level_files"][task + ".json"]
        and build["name"] == task
        and build["version"] == "1.0.5"
        and build["library"] == original["library"] == f"libdk_g1_sm_89_{build['key']}.so"
        and read(src / "cache.json") == {build["library"]: original["sha256"]}
        and sha(cache / build["library"]) == original["sha256"]
        and original["revision"] == REVISION,
        "wrong library or scene",
    )
    spec = {
        "check": CHECK,
        "task": task,
        "source": source,
        "partial": True,
        "last_saved": updates[-1],
        "updates": updates,
        "receipt": sha(src / "receipt.json"),
        "gpu": "L4",
        "revision": REVISION,
        "launcher": sha("scripts/modal_run.py"),
        "sha256": original["sha256"],
        **{k: build[k] for k in ("library", "key", "version", "scene")},
    }
    base = (*FILES, *MODULES, scene)
    require(
        all(sha(path) == prior["files"][path] for path in base), "source changed since training"
    )
    bundle = target / "bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    files = {
        **{p: p for p in base},
        **actors,
        "scripts/gpu_worker.py": "scripts/frozen_worker.py",
        "scripts/family_feedback.py": "scripts/family_feedback.py",
    }
    for path, original_path in files.items():
        (bundle / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original_path, bundle / path)
    write(bundle / "official.json", spec)
    hashes = {p: sha(bundle / p) for p in (*files, "official.json")}
    check_frozen_source(ledger, {"official": spec, "files": hashes})
    result = preflight(bundle, spec, hashes)
    write(bundle / "preflight.json", result)
    hashes["preflight.json"] = sha(bundle / "preflight.json")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "files": hashes,
        "official": spec,
        "base_revision": revision,
        "levels": [],
        "source_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
    }
    write(bundle / "bundle.json", manifest)
    job = {
        "check": CHECK,
        "engine": "control",
        "task": task,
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
        "projected_usd": round(600 * RATES["L4"], 6),
    }
    plan = {
        **manifest,
        "provider": "modal",
        "dry_run": True,
        "jobs": [job],
        "bundle_sha256": sha(bundle / "bundle.json"),
    }
    verify(bundle, plan)
    verified_inputs(bundle, cache, job)
    with chdir(bundle):
        verify_preflight(spec)
    write(target / "plan.json", plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=tuple(TASKS))
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(package(args.source, args.target)["official"])
