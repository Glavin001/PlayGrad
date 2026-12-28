"""Stage paired Kinetix engines, the original tapes and exactly the 22 frozen EMA actors."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts import joint_compile
from scripts import transfer_drift as drift
from scripts.bench_plan import FILES
from scripts.boundary_compile import MODELS, TASK, build_model, xml_hash
from scripts.boundary_replay import UPDATES
from scripts.contact_parity import summary
from scripts.modal_run import RATES, RESERVE, STATIC_CHECKS, verified_inputs, verify
from scripts.official_nabla import REVISION, require

JOB = "transfer-h4-001"
CACHE = Path("runs/cache-boundary")
CHECK = "boundary-replay"


def inputs(cache, task_name=TASK):
    joint = task_name != TASK
    source_job = joint_compile.SOURCES[task_name] if joint else JOB
    source = Path("reports/modal") / source_job
    task, run, _, chosen = drift.rows(source_job)
    receipt = read(source / "receipt.json")
    audit = read(drift.DEST / source_job / "drift.json")
    require(
        task == audit["task"] == task_name
        and audit["complete"]
        and receipt["status"] == "completed",
        "wrong source",
    )
    require(
        tuple(r["update"] for r in chosen) == UPDATES and (joint or audit["active"] == [4]),
        "unexpected checkpoints",
    )
    scene = f"upstream/Kinetix/kinetix/levels/{task}.json"
    require(
        sha(scene) == read("locks/inventory.json")["level_files"][task + ".json"],
        "scene drift",
    )
    if joint:
        (prior,) = read(source / "reservation.json")["plan"]["jobs"]
        require(
            prior["check"] == "bench-transfer"
            and prior["task"] == task
            and receipt["gpu"] == prior["gpu"] == "L40S"
            and not receipt["protocol_violation"],
            "wrong original hardware or protocol",
        )
        from playgrad.families import inputs as bindings

        models = {}
        for mode in joint_compile.MODELS:
            level = joint_compile.build_model(task, mode)
            build = read(cache / f"{task}-{mode}.json")
            require(
                bindings(level)[0] == audit["active"]
                and build["name"] == task
                and build["mode"] == mode
                and build["version"] == "1.0.5"
                and build["xml"] == xml_hash(level)
                and build["scene"] == sha(scene)
                and build["library"] == f"libdk_g1_sm_89_{build['key']}.so"
                and sha(cache / build["library"]) == build["sha256"],
                "wrong joint model",
            )
            models[mode] = build
        original = models["stock"]
    else:
        models = {label: read(cache / f"{label}.json") for label in MODELS}
        checked = read("reports/official/contact-parity/audit.json")
        require(
            checked["boundary_sha256"] == sha("playgrad/boundary.py"),
            "changed boundary adapter",
        )
        for label, build in models.items():
            level = build_model(label)
            require(
                build["xml"] == xml_hash(level) == checked["results"][JOB]["models"][label]["xml"],
                "model differs from CPU evidence",
            )
            require(
                build["task"] == task
                and build["version"] == "1.0.5"
                and build["name"] == label
                and build["library"] == f"libdk_g1_sm_89_{build['key']}.so",
                "wrong offline model",
            )
        original = models["baseline"]
    require(
        {original["library"]: original["sha256"]} == read(source / "cache.json"),
        "source library drift",
    )
    require(
        sha(run / "policy_spec.json") == receipt["hashes"]["bench/policy_spec.json"],
        "changed policy",
    )
    files = {
        p: Path(p)
        for p in (
            *FILES,
            scene,
            "notices/Kinetix.txt",
            "locks/inventory.json",
            "scripts/transfer_drift.py",
            "scripts/contact_parity.py",
            "scripts/boundary_compile.py",
        )
    }
    for module in (
        "engine",
        "physics",
        "levels",
        "boundary",
        "overlaps",
        "observations",
        "_kinetix_features",
    ):
        path = f"playgrad/{module}.py"
        files[path] = Path(path)
    if joint:
        for name in (
            "notices/Jax2D.txt",
            "scripts/joint_compile.py",
            "scripts/planar_probe.py",
            "scripts/planar_speed.py",
            *[
                f"playgrad/{m}.py"
                for m in (
                    "families",
                    "official_bridge",
                    "official_bridge_task",
                    "planar",
                    "planar_engine",
                    "planar_bridge",
                    "planar_kernels",
                )
            ],
        ):
            files[name] = Path(name)
    files["scripts/gpu_worker.py"] = Path("scripts/boundary_replay.py")
    files["actors/policy_spec.json"] = run / "policy_spec.json"
    checks = []
    for row, ref in zip(chosen, audit["checks"], strict=True):
        u = row["update"]
        name = f"actor_{u:06d}.npz"
        require(
            row["actor_sha256"] == ref["actor"] == receipt["hashes"]["bench/ckpt/" + name],
            "changed actor",
        )
        require(
            u == ref["update"]
            and row["nominal_return"] == ref["nominal"]
            and ref["original"] == {k: row[k] for k in ("outcome", "steps", "score")},
            "curve mismatch",
        )
        tape = drift.DEST / source_job / f"{u:06d}.npz"
        require(
            sha(tape) == ref["trace_sha256"] and ref["fresh_reference_exact"],
            "wrong replay",
        )
        files["actors/" + name] = run / "ckpt" / name
        files["reference/" + tape.name] = tape
        checks.append(
            {k: ref[k] for k in ("update", "original", "nominal", "actor", "trace_sha256")}
        )
    spec = {
        "task": task,
        "gpu": "L40S" if joint else "L4",
        "check": "joint-replay" if joint else CHECK,
        "source": source_job,
        "revision": REVISION,
        "launcher": sha("scripts/modal_run.py"),
        "models": models,
        "checks": checks,
        "libraries": {build["library"]: build["sha256"] for build in models.values()},
    }
    if joint:
        spec["active"] = audit["active"]
    return files, spec


def static_inputs(files, spec):
    """Reuse the identical coupled library and actors. Only the constraint schedule changes."""
    source = spec["source"].replace("transfer-", "joint-")
    folder = Path("reports/modal") / source
    receipt = read(folder / "receipt.json")
    previous = read(folder / "reservation.json")["plan"]
    old = previous["official"]
    require(
        receipt["status"] == "completed"
        and not receipt["protocol_violation"]
        and old["check"] == "joint-replay"
        and all(
            spec[k] == old[k] for k in ("source", "checks", "task", "active", "revision", "gpu")
        ),
        "wrong comparison receipt",
    )
    model = spec["models"]["coupled"]
    require(
        all(
            model[k] == v
            for k, v in old["models"]["coupled"].items()
            if k not in ("seconds", "built")
        ),
        "coupled model changed",
    )
    for key, path in files.items():
        if key not in ("playgrad/planar_engine.py", "scripts/gpu_worker.py"):
            require(previous["files"][key] == sha(path), f"unexpected input change {key}")
    spec.update(
        check="joint-static",
        comparison=source,
        baseline_receipt=sha(folder / "receipt.json"),
        models={"coupled": model},
        libraries={model["library"]: model["sha256"]},
    )
    files["playgrad/planar_static.py"] = Path("playgrad/planar_static.py")


def package(target, cache=CACHE, task=TASK, *, specialize=False, profile=False):
    inputs_by_name, spec = inputs(cache, task)
    if specialize or profile:
        require(task in joint_compile.SOURCES, "expected archived jointed task")
        static_inputs(inputs_by_name, spec)
    if profile:
        parent = spec["comparison"].replace("joint-", "static-")
        folder = Path("reports/modal") / parent
        require(verify_result(folder)["check"] == "joint-static", "invalid profile parent")
        spec.update(check="joint-profile", profile_parent=parent, profile_receipt=sha(folder / "receipt.json"))
        for module in ("planar_profile", "planar_components"):
            key = f"scripts/{module}.py"
            inputs_by_name[key] = Path(key)
    bundle = target / "bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    for name, src in inputs_by_name.items():
        require(not src.is_symlink(), f"symlink {src}")
        (bundle / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, bundle / name)
    write(bundle / "official.json", spec)
    files = {name: sha(bundle / name) for name in (*inputs_by_name, "official.json")}
    if task != TASK:
        subprocess.run(
            [sys.executable, "scripts/gpu_worker.py", "--cpu", "../cpu"],
            cwd=bundle,
            check=True,
            timeout=610,
            env={
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "JAX_PLATFORMS": "cpu",
                "PYTHONPATH": f"{bundle.resolve()}:/work/upstream/NablaPO/src:/work/upstream/NablaEngine/src",
            },
        )
        seal_preflight(target, files, spec)
        files["preflight.json"] = sha(bundle / "preflight.json")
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
        "check": spec["check"],
        "engine": "control",
        "task": task,
        "gpu": spec["gpu"],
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
        "projected_usd": round(600 * RATES[spec["gpu"]], 6),
    }
    plan = {
        "provider": "modal",
        "dry_run": True,
        "jobs": [job],
        **manifest,
        "bundle_sha256": sha(bundle / "bundle.json"),
    }
    verify(bundle, plan)
    verified_inputs(bundle, cache, job)
    write(target / "plan.json", plan)
    return plan


def seal_preflight(target, files, spec):
    cpu = target / "cpu"
    term = read(cpu / "terminal.json")
    evaluation = verify_result(cpu)
    probe = read(cpu / "coupled/gradients.json")
    require(
        term["status"] == "completed"
        and term["returncode"] == 0
        and evaluation["cpu_preflight"]
        and probe["finite"]
        and probe["disconnected_peak"] == 0
        and probe["level"] == spec["task"]
        and all(
            v["same_observation_max_command_delta"] == 0 for v in evaluation["models"].values()
        ),
        "failed CPU preflight",
    )
    extra = {}
    if spec["check"] in STATIC_CHECKS:
        baseline = Path("reports/official/jointed-rules") / spec["comparison"]
        comparison = compare_static(cpu / "coupled", baseline)
        for mode in ("open", "closed"):
            metrics = evaluation["models"]["coupled"]["summary"][mode]
            require(
                not metrics["prefixes"] and not metrics["different_outcomes"],
                "diagnostic outcome drift",
            )
        extra["comparison"] = comparison
        if spec["check"] == "joint-profile":
            extra["profile"] = sha(cpu / "coupled/profile.json")
    write(
        target / "bundle/preflight.json",
        {
            **extra,
            "inputs": files,
            "finite": True,
            "status": term["status"],
            "returncode": term["returncode"],
            "terminal": sha(cpu / "terminal.json"),
            "evaluation": sha(cpu / "evaluation.json"),
            "gradients": sha(cpu / "coupled/gradients.json"),
            "speed": sha(cpu / "coupled/speed.json"),
        },
    )


def compare_static(folder, baseline):
    """Compare identical 22-lane inputs to the archived coupled gradient test for this backend."""
    before, after = (read(p / "gradients.json") for p in (baseline, folder))
    require(
        after["backend"] == before["backend"] + "_static"
        and after["finite"]
        and after["disconnected_peak"] == 0
        and all(
            after[k] == before[k]
            for k in (
                "updates",
                "level",
                "projection",
                "active",
                "live_decisions",
                "events",
                "horizon",
                "epsilon",
            )
        ),
        "probe drift",
    )
    delta = {}
    for key, a, b in (
        ("score", before["base"]["score"], after["base"]["score"]),
        ("velocity", before["base"]["velocity"], after["base"]["velocity"]),
        ("score_vjp", before["score_vjp"], after["score_vjp"]),
        (
            "velocity_vjp",
            [r["velocity"]["reverse"] for r in before["rows"]],
            [r["velocity"]["reverse"] for r in after["rows"]],
        ),
    ):
        delta[key] = float(np.max(abs(np.asarray(a) - b)))
    old, new = (read(p / "speed.json") for p in (baseline, folder))
    return {
        "max_abs": delta,
        "baseline_gradient": sha(baseline / "gradients.json"),
        "baseline_speed": sha(baseline / "speed.json"),
        "window_speedup": old["median_s"] / new["median_s"],
    }


def verify_result(path):
    """Check either a returned immutable device receipt or an explicitly local preflight."""
    evaluation = read(path / "evaluation.json")
    task = evaluation["task"]
    joint = task != TASK
    source_job = joint_compile.SOURCES[task] if joint else JOB
    specialized = evaluation.get("check") in STATIC_CHECKS
    labels = ("coupled",) if specialized else (joint_compile.MODELS if joint else MODELS)
    require(evaluation["source"] == source_job, "wrong source")
    cpu = evaluation["cpu_preflight"]
    audit = read(drift.DEST / source_job / "drift.json")
    expected = (
        audit if joint else read("reports/official/contact-parity/audit.json")["results"][JOB]
    )
    if cpu:
        require(not (path / "receipt.json").exists(), "invalid CPU receipt")
    else:
        receipt = read(path / "receipt.json")
        plan = read(path / "reservation.json")["plan"]
        (job,) = plan["jobs"]
        spec = plan["official"]
        require(
            job["check"] == (evaluation["check"] if specialized else "joint-replay" if joint else CHECK)
            and job["engine"] == "control"
            and job["task"] == task
            and receipt["status"] == "completed"
            and not receipt["protocol_violation"],
            "wrong run",
        )
        require(
            read(path / "launcher.json")["sha256"] == spec["launcher"]
            and read(path / "cache.json") == spec["libraries"],
            "wrong launch or libraries",
        )
        required = {"evaluation.json", "terminal.json"}
        if job["check"] == "joint-profile":
            required.update(("coupled/profile.json", "coupled/window.hlo.gz", "coupled/device.json.gz"))
        if joint:
            require(receipt["gpu"] == job["gpu"] == "L40S", "unmatched GPU")
            required.update(f"{label}/speed.json" for label in labels)
        for label in labels:
            required.add(f"{label}/result.json")
            if joint:
                required.add(f"{label}/gradients.json")
            required.update(f"{label}/{u:06d}.npz" for u in UPDATES)
        require(required <= receipt["hashes"].keys(), "incomplete receipt")
        for name, digest in receipt["hashes"].items():
            file = path / name
            require(
                file.resolve().is_relative_to(path.resolve())
                and not file.is_symlink()
                and sha(file) == digest,
                "changed result file",
            )
    for label in labels:
        model = read(path / label / "result.json")
        if joint:
            require(
                model["xml"] == xml_hash(joint_compile.build_model(task, label)),
                "unexpected joint model",
            )
            if label == "coupled" or not cpu:
                validate_probe(path / label, task, audit["active"], cpu)
        else:
            require(model["xml"] == expected["models"][label]["xml"], "unexpected XML")
        require(
            all(model[k] == v for k, v in evaluation["models"][label].items()),
            "summary drift",
        )
        if evaluation.get("check") == "joint-profile":
            from scripts.planar_profile import verify_profile
            verify_profile(path / label, cpu)
        if specialized:
            require(model["runtime"]["solver"] == "static", "missing schedule")
        if cpu:
            require(
                model["runtime"]["engine"]
                == ("cpu_free_step_numerical_diagnostic_static" if specialized else "mujoco_cpu"),
                "unexpected preflight",
            )
        else:
            require(
                model["runtime"]["engine"] == "forest"
                and model["runtime"]["key"] == spec["models"][label]["key"]
                and model["diagnostics"]["fwd_calls"] > 0,
                "unexpected GPU build or no forward calls",
            )
        for row, ref, previous in zip(
            model["checks"], audit["checks"], expected["checks"], strict=True
        ):
            u = ref["update"]
            require(
                all(
                    row[k] == ref[k]
                    for k in ("update", "actor", "trace_sha256", "original", "nominal")
                ),
                "wrong actor",
            )
            trajectory = path / label / f"{u:06d}.npz"
            tape = drift.DEST / source_job / trajectory.name
            require(
                sha(trajectory) == row["replay_sha256"] and sha(tape) == ref["trace_sha256"],
                "wrong trace",
            )
            with np.load(trajectory) as archive, np.load(tape) as original:
                truth = {
                    k.removeprefix("original_"): original[k]
                    for k in original.files
                    if k.startswith("original_")
                }
                for mode in ("open", "closed"):
                    trace = {
                        k.removeprefix(mode + "_"): archive[k]
                        for k in archive.files
                        if k.startswith(mode + "_")
                    }
                    metrics = row[mode]
                    n = metrics["steps"]
                    require(
                        0 < n <= 256
                        and trace["q"].shape == trace["v"].shape == (n + 1, truth["q"].shape[1])
                        and trace["actions"].shape == (n, 6)
                        and trace["observations"].shape == (n, truth["observations"].shape[1])
                        and all(
                            trace[key].shape == (n,)
                            for key in ("events", "rewards", "contacts", "scores")
                        )
                        and all(np.isfinite(v).all() for v in trace.values()),
                        "invalid trajectory",
                    )
                    np.testing.assert_allclose(
                        trace["scores"], np.cumsum(trace["rewards"]), rtol=0, atol=1e-5
                    )
                    require(not trace["events"][:-1].any(), "post-terminal trace")
                    if mode == "open":
                        np.testing.assert_array_equal(trace["actions"], truth["actions"][:n])
                    outcome = {
                        1: "goal",
                        -1: "hazard",
                        0: "timeout" if n == 256 else "prefix",
                    }[int(trace["events"][-1])]
                    require(
                        outcome == metrics["outcome"]
                        and (
                            outcome != "prefix" or (mode == "open" and n == len(truth["actions"]))
                        ),
                        "incorrect event",
                    )
                    observed = drift.compare(truth, trace, outcome, audit["active"], row["nominal"])
                    for key in (
                        "score",
                        "max_applied_error",
                        "max_observation_error",
                        "max_pose_error",
                    ):
                        np.testing.assert_allclose(
                            metrics[key], observed[key], atol=1e-6, rtol=1e-6
                        )
                    if cpu and not specialized:
                        prefix = {"stock": "full", "coupled": "planar"}.get(label, label)
                        target = previous[f"{prefix}_{mode}"]
                        require(
                            outcome == target["outcome"] and n == target["steps"],
                            "CPU replay changed",
                        )
                        np.testing.assert_allclose(
                            metrics["score"], target["score"], rtol=0, atol=1e-6
                        )
        for mode in ("open", "closed"):
            require(
                summary(model["checks"], mode) == model["summary"][mode],
                "incorrect aggregate",
            )
    return evaluation


def validate_probe(folder, task, active, cpu):
    from playgrad.families import STEPS

    speed = read(folder / "speed.json")
    require(
        speed["worlds"] == 512
        and speed["horizon"] == 8
        and speed["gamma"] == 0.99
        and speed["remat"]
        and speed["median_s"] == np.median(speed["samples_s"])
        and speed["physics_only_scaled_s"] == 24414 * speed["median_s"]
        and (not cpu or (speed["last_finite"] and not speed["last_event_worlds"])),
        "wrong timing window",
    )
    p = read(folder / "gradients.json")
    require(
        p["level"] == task
        and p["updates"] == list(UPDATES)
        and p["horizon"] == 8
        and p["batch"] == len(UPDATES)
        and p["active"] == active
        and p["epsilon"] == STEPS,
        "wrong VJP inputs",
    )
    inactive = min(set(range(6)) - set(active))
    expected = {
        (lane, b, e) for lane in range(len(UPDATES)) for b in [*active, inactive] for e in STEPS
    }
    require(
        len(p["rows"]) == len(expected)
        and {(r["lane"], r["binding"], r["epsilon"]) for r in p["rows"]} == expected,
        "incomplete gradient probes",
    )
    if not cpu:
        require(p["cumulative_diagnostics"]["bwd_calls"] > 0, "missing CUDA gradients")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-result", action="store_true")
    parser.add_argument("target", type=Path)
    parser.add_argument("--joint", choices=joint_compile.SOURCES)
    parser.add_argument("--specialize", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Profile the archived specialized solver")
    args = parser.parse_args()
    if args.profile and not args.joint:
        parser.error("--profile requires --joint")
    if args.specialize and not args.joint:
        parser.error("--specialize requires --joint")
    print(
        verify_result(args.target)
        if args.verify_result
        else (
            package(args.target, Path("runs/cache-joint"), args.joint, specialize=args.specialize, profile=args.profile)
            if args.joint
            else package(args.target)
        )["jobs"]
    )
