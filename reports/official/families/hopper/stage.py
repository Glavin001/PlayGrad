"""Build an isolated, authenticated Hopper-only control replay. No cloud calls."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from playgrad.files import read, sha, write
from playgrad.supervisor import run
from scripts.bench_plan import FILES
from scripts.frozen_plan import MODULES
from scripts.modal_run import RATES, RESERVE, collect, verified_inputs, verify
from scripts.official_nabla import REVISION, require
from device import CHECK, SOURCE, TASK, WITNESS, verify_preflight

HERE = Path(__file__).resolve().parent


def package(target):
    cache = Path("runs/cache-transfer")
    src = Path("reports/modal") / SOURCE
    prior = read(src / "reservation.json")["plan"]
    receipt = read(src / "receipt.json")
    original = prior["official"]
    build = read(cache / (TASK + ".json"))
    scene = f"upstream/Kinetix/kinetix/levels/{TASK}.json"
    require(
        receipt["status"] == "completed" and not receipt["protocol_violation"]
        and prior["jobs"][0]["check"] == "bench-transfer"
        and build["scene"] == sha(scene) == read("locks/inventory.json")["level_files"][TASK + ".json"]
        and build["name"] == original["task"] == TASK and build["version"] == "1.0.5"
        and build["library"] == original["library"] == f"libdk_g1_sm_89_{build['key']}.so"
        and read(src/"cache.json") == {build["library"]: original["sha256"]}
        and sha(cache/build["library"]) == original["sha256"]
        and original["revision"] == REVISION, "wrong source, scene or engine")
    witness = read(HERE / "original.json")
    require(witness["witness_sha256"] == sha(HERE/"witness.npz") == WITNESS
            and len(witness["checks"]) == 4
            and all(r["GoalR"] and r["first_goal"] == 113 for r in witness["checks"])
            and all(sha(p) == digest for p, digest in witness["source_sha256"].items()),
            "wrong original witness")
    spec = dict(check=CHECK, task=TASK, source=SOURCE, gpu="L4", receipt=sha(src/"receipt.json"),
                revision=REVISION, launcher=sha("scripts/modal_run.py"), sha256=original["sha256"],
                witness=WITNESS, original=sha(HERE/"original.json"),
                **{k:build[k] for k in ("library","key","version","scene")})
    base = (*FILES, *MODULES, scene)
    require(all(sha(p) == prior["files"][p] for p in base), "source drift since Hopper training")
    bundle = target/"bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    inputs = {**{p:p for p in base}, "scripts/gpu_worker.py":HERE/"device.py",
              "scripts/search.py":HERE/"search.py", "witness.npz":HERE/"witness.npz"}
    for path, source in inputs.items():
        (bundle/path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, bundle/path)
    write(bundle/"official.json", spec)
    files = {p:sha(bundle/p) for p in (*inputs, "official.json")}
    env = dict(PLAYGRAD_CHECK=CHECK, PLAYGRAD_ENGINE="control", JAX_PLATFORMS="cpu",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(bundle.resolve()))
    out = (target/"cpu").resolve()
    with chdir(bundle), patch.dict(os.environ, env):
        terminal = run([sys.executable, "scripts/gpu_worker.py", "--cpu-child", str(out)], out, 180)
    result = read(out/"evaluation.json")
    require(terminal == read(out/"terminal.json") and result["fixed"]["trace"] == sha(out/"fixed.npz")
            and not result["training"] and result["task"] == TASK
            and result["fixed"]["event"] == "hazard" and result["fixed"]["steps"] == 49,
            "bad CPU preflight")
    if result["search"] and result["search"]["replay"]:
        require(result["search"]["replay"]["trace"] == sha(out/"candidate.npz"), "wrong candidate")
        require(result["search"]["proposed_sha256"] == sha(out/"proposed.npz"), "wrong proposal")
        with np.load(out/"proposed.npz") as proposal, np.load(out/"candidate.npz") as replay:
            np.testing.assert_array_equal(proposal["actions"][:len(replay["actions"])], replay["actions"])
    # Exercise the real path and size checks in a disposable CPU-only directory.
    with TemporaryDirectory() as d:
        artifacts = {p.name:p.read_bytes() for p in out.iterdir()}
        collect(Path(d), (artifacts, dict(seconds=terminal["elapsed_seconds"], returncode=0)))
        require(read(Path(d)/"receipt.json")["hashes"] == {p.name:sha(p) for p in out.iterdir()},
                "CPU collector mismatch")
    write(bundle/"preflight.json", dict(inputs=files, status=terminal["status"],
                                        returncode=terminal["returncode"], cpu=result))
    files["preflight.json"] = sha(bundle/"preflight.json")
    revision = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    manifest = dict(files=files, base_revision=revision, levels=[], official=spec,
                    source_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
    write(bundle/"bundle.json", manifest)
    job = dict(check=CHECK, engine="control", task=TASK, gpu="L4", cpu=4, memory_mib=16384,
               max_calls=1, max_gpu_seconds=600, retries=0, timeout=590, startup_timeout=120,
               work_cutoff=540, publication_cutoff=575, reservation_usd=RESERVE,
               projected_usd=round(600*RATES["L4"],6))
    plan = dict(**manifest, provider="modal", dry_run=True, jobs=[job], bundle_sha256=sha(bundle/"bundle.json"))
    verify(bundle, plan)
    verified_inputs(bundle, cache, job)
    with chdir(bundle):
        verify_preflight()
    write(target/"plan.json", plan)
    print(result)


if __name__ == "__main__":
    package(Path(sys.argv[1]))
