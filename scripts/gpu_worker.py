"""Single supervised worker for a prebuilt CUDA image. No provider or scheduling API."""
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

from playgrad.files import read, sha, write
from playgrad.supervisor import run


def check_actor(path, updates):
    import numpy as np
    from nablapo.core import checkpoint
    before, _ = checkpoint.read(path/"ckpt/actor_000000.npz")
    after, meta = checkpoint.read(path/f"ckpt/actor_{updates:06d}.npz")
    if meta["update"] != updates or not all(np.isfinite(x).all() for x in after.values()):
        raise ValueError("Invalid actor checkpoint")
    if not any(not np.array_equal(before[k], v) for k, v in after.items() if "obs_norm" not in k):
        raise ValueError("No policy update")
    full, meta = checkpoint.read(path/f"ckpt/full_{updates:06d}.npz")
    if meta["update"] != updates or not {"actor", "critic", "opt_actor"} <= set(checkpoint.names(full)):
        raise ValueError("Incomplete learner checkpoint")


def check_ppo(path, updates):
    import numpy as np
    from nablapo.core import checkpoint
    before, _ = checkpoint.read(path/"ckpt/actor_000000.npz")
    after, meta = checkpoint.read(path/f"ckpt/actor_{updates:06d}.npz")
    if meta["update"] != updates or not any(not np.array_equal(before[k],v) for k,v in after.items() if "obs_norm" not in k):
        raise ValueError("Invalid PPO checkpoint")
    full, meta = checkpoint.read(path/f"ckpt/full_{updates:06d}.npz")
    if meta["update"] != updates or not {"params","optimizer","state","norm","key"} <= set(checkpoint.names(full)):
        raise ValueError("Incomplete PPO state")
    if not all(np.isfinite(v).all() for v in full.values()):
        raise FloatingPointError("Nonfinite PPO state")


def family_job(target, check):
    results = {}
    bundle = read("bundle.json")
    levels = bundle["levels"]
    if (check == "family-tape") != bundle.get("family_tape", False):
        raise ValueError("Tape mode does not match bundle")
    if check == "family-tape" and (len(levels) > 4 or len(set(levels)) != len(levels)):
        raise ValueError("Invalid tape group")
    if not levels or (check == "family-train" and len(levels) != 1):
        raise ValueError("Invalid family count")
    for name in levels:
        if time.monotonic() > float(os.environ["PLAYGRAD_DEADLINE"])-100:
            raise TimeoutError("Insufficient time for next model")
        package = Path("runs/families")/name
        if check == "family-planar":
            out = target/"levels"/name
            subprocess.run([sys.executable, "scripts/planar_probe.py", name, "--out", out, "--cuda"],
                           check=True, timeout=150)
            probe = read(out/"probe.json")
            if probe["backend"] != "nabla_cuda_planar" or not probe["motion"]["permutation"]:
                raise ValueError("Incomplete planar probe")
            results[name] = dict(build=probe["build"], motion=probe["motion"], seconds=probe["seconds"])
        elif check == "family-windows":
            out = target/"levels"/name
            subprocess.run([sys.executable, "scripts/windows.py",package,"--cuda","--out",out],check=True,timeout=100)
            record = read(out/"windows.json")
            if record["backend"]!="nabla_cuda" or len(record["windows"])!=8:
                raise ValueError("Missing device windows")
            results[name] = dict(warnings=record["warnings"],cache_hit=record["cache_hit"])
        elif check == "family-train":
            out = target/"task"
            cmd = [sys.executable, "scripts/family_train.py", package, "90", out]
            subprocess.run(cmd,check=True,timeout=300)
            check_actor(out,64)
            subprocess.run([*cmd,"--evaluate","--backend","nabla_cuda"],check=True)
            results[name] = read(out/"nabla_cuda.json")
        elif check == "family-tape":
            out = target/"levels"/name
            subprocess.run([sys.executable,"scripts/families_gpu.py",package,"--out",out,"--tape-only"],
                           check=True,timeout=100)
            record = read(out/"family.json")
            tape = record["native_replay"]
            if (not record["completed"] or not record["tape_only"] or record["level"] != name
                    or record["actual_backend"] != "nabla_cuda" or record["trace_sha256"] != sha(out/"decisions.npz")
                    or record["manifest_sha256"] != sha(package/"manifest.json")
                    or not 1 <= tape["decisions"] <= 4*96
                    or tape["substeps"] != tape["decisions"] * record["model"]["substeps"]
                    or {"motion","camera","sensitivities","sensitivity_checks"} & record.keys()):
                raise ValueError("Incomplete or unexpected device tape")
            results[name] = {k:record[k] for k in ("completed","build","native_replay","trace_sha256","solver_warnings")}
        elif check == "family-probe":
            out = target/"levels"/name
            subprocess.run([sys.executable,"scripts/families_gpu.py",package,"--out",out],check=True,timeout=100)
            record = read(out/"family.json")
            results[name] = {k:record[k] for k in ("completed","build","camera","solver_warnings","sensitivity_checks")}
        else:
            raise ValueError("Unknown family check")
        write(target/"family-progress.json", results)
    write(target/"evaluation.json",dict(check=check,levels=results))


def edge_job(target):
    from playgrad.edge import STARTS, FRICTIONS
    results = {}
    for start in STARTS:
        for friction in FRICTIONS:
            endpoint = f"{start}-{friction}"
            out = target/endpoint
            subprocess.run([sys.executable,"scripts/edge_gpu.py","--start",start,"--friction",friction,
                            "--render","--out",out],check=True,timeout=85)
            results[endpoint] = read(out/"edge-gpu.json")["all_outcomes"]
    write(target/"evaluation.json",dict(check="edge-probe",outcomes=results))


def worker(target):
    for name, digest in read("bundle.json")["files"].items():
        if sha(name) != digest:
            raise RuntimeError(f"bundle drift: {name}")
    import jax
    import nablaengine
    from playgrad.engine import require_cuda
    require_cuda()
    candidate = os.environ["PLAYGRAD_ENGINE"] == "candidate"
    if nablaengine.__version__ != ("1.1.0" if candidate else "1.0.5"):
        raise ValueError("Unexpected engine")
    def capture(*args):
        return subprocess.check_output(args, text=True)
    write(target/"device.json", dict(device=str(jax.devices()[0]), engine=nablaengine.__version__,
                                     jax=jax.__version__, python=sys.version, cuda=capture("nvcc","--version"),
                                     gpu=jax.devices()[0].device_kind, compiler=capture("g++","--version"),
                                     disk=capture("df","-h","."), manifest=sha("bundle.json"),
                                     driver=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                                                     "--format=csv,noheader"], text=True)))
    # Each model has its own process. The parent keeps one shared clock.
    check = os.environ.get("PLAYGRAD_CHECK","integration-smoke")
    task = target/"task"
    if check.startswith("dense-"):
        method = check.removeprefix("dense-")
        begin = time.monotonic()
        subprocess.run([sys.executable,"scripts/dense_trial.py",method,task,"--seed",os.environ["PLAYGRAD_SEED"]],
                       check=True,timeout=300)
        elapsed = time.monotonic()-begin
        (check_ppo if method=="ppo" else check_actor)(task,256)
        subprocess.run([sys.executable,"scripts/closed_eval.py",task,"--backend","nabla_cuda"],check=True,timeout=100)
        write(target/"evaluation.json",dict(check=check,learner_process_s=elapsed,
              trial=read(task/"trial.json"),task=read(task/"nabla_cuda.json")))
        return
    if check.startswith("family-dense-"):
        name, = read("bundle.json")["levels"]
        package = Path("runs/families")/name
        seed = os.environ["PLAYGRAD_SEED"]
        ppo = check=="family-dense-ppo"
        worker_module = "scripts.family_ppo" if ppo else "scripts.family_dense"
        options = [] if ppo else ["--method",check.removeprefix("family-dense-")]
        subprocess.run([sys.executable,"-m",worker_module,package,seed,task,
                        "--updates","64",*options],check=True,timeout=300)
        (check_ppo if ppo else check_actor)(task,64)
        subprocess.run([sys.executable,"scripts/family_train.py",package,seed,task,
                        "--evaluate","--backend","nabla_cuda"],check=True,timeout=120)
        write(target/"evaluation.json",dict(check=check,levels={name:read(task/"nabla_cuda.json")}))
        return
    if check in ("family-planar", "family-probe", "family-tape", "family-train","family-windows","edge-probe"):
        if not candidate:
            raise ValueError("Candidate image required")
        return edge_job(target) if check == "edge-probe" else family_job(target,check)
    if check == "ppo-replay":
        if not candidate:
            raise ValueError("Candidate image required")
        package="runs/ppo-device"
        digest=read("bundle.json")["files"][package+"/actor.json"]
        subprocess.run([sys.executable, "scripts/ppo_device.py", package, "--sha256", digest,
                        "--cuda", "--out", task], check=True, timeout=120)
        score=read(task/"score.json")
        if not score["completed"] or score["backend"]!="nabla_cuda" or score["attempts"]!=20:
            raise ValueError("Incomplete frozen policy replay")
        write(target/"evaluation.json",dict(check=check, task=score, training=False))
        return
    if check == "control-score":
        if candidate:
            raise ValueError("Control score requires 1.0.5")
        shutil.copytree("reports/modal/h4-control-003/task", task)
        check_actor(task, 1)
        subprocess.run([sys.executable, "scripts/closed_eval.py", task, "--backend", "nabla_cuda"], check=True)
        write(target/"evaluation.json",dict(check=check, task=read(task/"nabla_cuda.json"),training=False))
        return
    if not candidate:
        control = target/"control"
        # Only evaluate the existing upstream control. Never extend its training clock.
        prior = Path("reports/modal/h4-control-002/control")
        check_actor(prior, 32)
        shutil.copytree(prior, control)
        subprocess.run([sys.executable, "scripts/bench_eval.py", control], check=True)
    if not candidate and check != "integration-smoke":
        raise ValueError("Only the integration control runs on 1.0.5")
    if check == "integration-smoke":
        probe = [sys.executable, "scripts/gpu_smoke.py", "--out", target/"probe.json"]
        subprocess.run(probe if candidate else [*probe, "--physics-only"], check=True)
    if check == "critic-precision":
        source = Path("reports/modal/critic-replay-001")
        ref = source/"task"
        updates = read(ref/"gradients.json")["direction_updates"]
        for mode in ("critic","both"):
            subprocess.run([sys.executable, "scripts/critic_direction.py", "--cuda", "--run", ref,
                            "--snapshots", source/"directions", "--precision", mode,
                            "--out", target/mode, "--updates", *map(str, updates)],
                           check=True, timeout=145)
        subprocess.run([sys.executable, "scripts/critic_batch.py", "--cuda", "--run", ref,
                        "--out", target/"batches"], check=True, timeout=170)
        write(target/"evaluation.json",dict(check=check, direction_updates=updates,
              source="critic-replay-001", training=False))
        return
    if check in ("critic-replay","critic-lr"):
        begin = time.monotonic()
        options = ["--smaller-rate"] if check=="critic-lr" else []
        subprocess.run([sys.executable, "scripts/critic_replay.py", task,*options], check=True, timeout=200)
        elapsed = time.monotonic()-begin
        check_actor(task, 256)
        audit = read(task/"gradients.json")
        if audit["paired_updates"] != list(range(1,257)):
            raise RuntimeError("Missing full checkpoints")
        expected = .0006 if options else .003
        if read(task/"config.json")["values"]["learner.targets.lr"]!=expected:
            raise ValueError("Wrong regression learning rate")
        paired = [] if options else audit["direction_updates"]
        if paired:
            subprocess.run([sys.executable, "scripts/critic_direction.py", "--cuda", "--run", task,
                            "--out", target/"directions", "--updates", *map(str, paired)],
                           check=True, timeout=200)
        subprocess.run([sys.executable, "scripts/closed_eval.py", task, "--backend", "nabla_cuda"],
                       check=True, timeout=90)
        write(target/"evaluation.json", dict(check=check, learner_process_s=elapsed,
              direction_updates=paired, full_checkpoints=256,
              trial=read(task/"trial.json"), task=read(task/"nabla_cuda.json")))
        return
    if check.startswith("native-"):
        method = check.removeprefix("native-")
        begin=time.monotonic()
        subprocess.run([sys.executable,"scripts/native_trial.py",method,task],check=True,timeout=300)
        elapsed=time.monotonic()-begin
        (check_ppo if method=="ppo" else check_actor)(task,256)
        subprocess.run([sys.executable,"scripts/closed_eval.py",task,"--backend","nabla_cuda"],check=True,timeout=100)
        write(target/"evaluation.json",dict(check=check,learner_process_s=elapsed,
              trial=read(task/"trial.json"),task=read(task/"nabla_cuda.json")))
        return
    if check == "matched-shac":
        cmd = [sys.executable, "-m", "playgrad.shac", "90", task]
    elif check == "matched-ppo":
        cmd = [sys.executable, "-m", "playgrad.ppo", "90", task]
    else:
        mode = "gpu-thrust" if check == "matched-nablapo" else "gpu-smoke"
        cmd = [sys.executable, "-m", "playgrad.train", mode, "90", task]
    start = time.monotonic()
    subprocess.run(cmd, check=True, timeout=300)
    train_seconds = time.monotonic()-start
    if check != "matched-ppo":
        check_actor(task, 1 if check=="integration-smoke" else 64)
    subprocess.run([sys.executable, "scripts/closed_eval.py", task, "--backend", "nabla_cuda"], check=True)
    write(target/"evaluation.json", dict(probe=read(target/"probe.json") if check=="integration-smoke" else None,
                                         check=check, learner_process_s=train_seconds,
                                         training=read(task/'training.json') if (task/'training.json').exists() else None,
                                         task=read(task/"nabla_cuda.json")))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        worker(Path(sys.argv[2]))
    else:
        # An exclusive run directory on the attached output filesystem is required.
        out = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
        if out.parent != Path("/outputs") or out.name in ("", ".", ".."):
            raise ValueError("invalid run ID")
        # Charge the initial distributed claim and process startup to this same run.
        deadline = float(os.environ["PLAYGRAD_DEADLINE"])
        run([sys.executable, __file__, "--child", str(out)], out, min(600, int(deadline-time.monotonic())))
