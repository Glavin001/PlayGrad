"""Build one offline, no-resume official benchmark package in Linux Docker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

from playgrad.files import read, sha, write
from scripts.modal_run import RATES, RESERVE, SM90_TASKS, verify, verified_inputs
from scripts.official_nabla import recipe, REVISION, BRAX_ASSETS, BRAX_SHA

FILES = ("Dockerfile.cuda", "locks/sources.txt", "locks/cuda-linux-x86_64.txt", "scripts/sources.sh",
         "fixtures/h4.xml", "scripts/precompile.py", "playgrad/__init__.py", "playgrad/files.py",
         "playgrad/supervisor.py", "scripts/official_nabla.py", "scripts/bench_compile.py")


def package(task, target, source=Path("runs/cache-bench"), *, transfer=False, free_disk=False, matched_control=False, gpu="L4"):
    from nablapo.config import resolve
    extra = {}
    feedback = False
    check = "bench-transfer" if transfer else "bench-official"
    if gpu == "H100" and (not transfer or task not in SM90_TASKS or free_disk or matched_control):
        raise ValueError("H100 requires a supported full stock transfer")
    arch = "sm_90" if gpu == "H100" else "sm_89"
    if matched_control:
        if not transfer or free_disk or task != "s/h4_thrust_aim" or gpu != "L40S":
            raise ValueError("Expected the L40S stock H4 control")
        check = "boundary-control"
        extra["playgrad/boundary.py"] = "playgrad/boundary.py"
    if free_disk:
        from scripts.boundary_compile import TASK, build_model, xml_hash
        if not transfer or task != TASK:
            raise ValueError("Paired contact validation requires H4")
        check = "boundary-transfer"
        extra["playgrad/boundary.py"] = "playgrad/boundary.py"
    if transfer:
        from playgrad.transfer import FAMILY_SCENES, resolved_transfer
        feedback = task in FAMILY_SCENES
        if feedback:
            for module in ("bench_worker", "boundary_replay", "transfer_drift", "contact_parity", "boundary_compile"):
                path = f"scripts/{module}.py"
                extra[path] = path
        effective, protocol = resolved_transfer(task, free_disk=free_disk)
        scene = f"upstream/Kinetix/kinetix/levels/{task}.json"
        if sha(scene) != read("locks/inventory.json")["level_files"][task+".json"]:
            raise ValueError("Kinetix source drift")
        extra.update({path:path for path in (scene, "locks/inventory.json", "notices/Kinetix.txt",
                 "scripts/transfer_compile.py", "scripts/transfer_run.py")})
        for module in ("engine", "levels", "physics", "overlaps", "_kinetix_features", "observations",
                       "official_bridge", "official_bridge_task", "transfer"):
            name = f"playgrad/{module}.py"
            extra[name] = name
    else:
        effective, protocol = recipe(task)
        if task in BRAX_ASSETS:
            base = Path("reports/official/families/bench/assets")
            xml = "brax/envs/assets/" + BRAX_ASSETS[task]
            if sha(base / xml) != BRAX_SHA[BRAX_ASSETS[task]]:
                raise ValueError("Brax release asset changed")
            extra["scripts/brax_train.py"] = "scripts/brax_train.py"
            extra.update({xml: base / xml, "brax/LICENSE": base / "brax/LICENSE"})
    audited = Path("reports/official/nabla")/(("cheetah-run" if transfer else task)+".resolved.toml")
    if not transfer and task not in ("cartpole-swingup", "cartpole-swingup_sparse", "cheetah-run"):
        audited = Path("reports/official/families/bench") / (task + ".resolved.toml")
    if (resolve(audited).values != (recipe("cheetah-run")[0] if transfer else effective).values or
            Path("locks/sources.txt").read_text().split()[1] != REVISION):
        raise ValueError("Release or resolved recipe drifted")
    if free_disk:
        build = read(source/"free.json")
        verified = read("reports/modal/h4-boundary-001/reservation.json")["plan"]["official"]
        replay = read("reports/modal/h4-boundary-001/free/result.json")
        if (build != verified["models"]["free"] or build["task"] != task or
            build["sha256"] != sha(source/build["library"]) or build["xml"] != xml_hash(build_model("free")) or
            replay["xml"] != build["xml"] or replay["runtime"]["key"] != build["key"] or
            replay["solver_warnings"] or replay["summary"]["closed"]["different_outcomes"] or
            replay["summary"]["closed"]["completed"] != len(verified["checks"])):
            raise ValueError("Missing paired H4 model evidence")
        build = dict(build, name=task, scene=sha(scene))
    else:
        build = read(source/(task+".json"))
    if transfer and (build["version"] != "1.0.5" or build["scene"] != sha(scene)):
        raise ValueError("Mismatched engine or scene")
    library = source/build["library"]
    if (build["name"] != task or library.parent != source
            or build.get("arch","sm_89") != arch
            or library.name != f"libdk_g1_{arch}_{build['key']}.so"):
        raise ValueError("Wrong offline build")
    spec = dict(task=task, gpu=gpu, library=library.name, sha256=sha(library), revision=REVISION,
                launcher=sha("scripts/modal_run.py"))
    if gpu == "H100":
        flags = {k:["-arch=sm_90"] for k in ("forward","adjoint")}
        if build.get("arch_flags") != flags or build.get("sha256") != spec["sha256"]:
            raise ValueError("Hopper library does not match compiler record")
        spec["arch"] = arch
        extra["scripts/transfer_sm90.py"] = "scripts/transfer_sm90.py"
    if feedback:
        spec["frozen_feedback"] = True
    if free_disk:
        spec["contact_xml"] = build["xml"]
    bundle = target/"bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    inputs = {name: name for name in FILES}
    inputs.update(extra)
    inputs.update({"scripts/gpu_worker.py": "scripts/family_feedback.py" if feedback else "scripts/bench_worker.py", "recipe.toml": audited})
    for path, original in inputs.items():
        (bundle/path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(original, bundle/path)
    write(bundle/"official.json", dict(**spec, values=effective.values, protocol=protocol))
    files = {name:sha(bundle/name) for name in (*inputs, "official.json")}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(files=files, base_revision=revision, levels=[], official=spec,
                    source_sha256=sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
    write(bundle/"bundle.json", manifest)
    job = dict(check=check, engine="control", task=task, gpu=gpu, cpu=4, memory_mib=16384,
               max_calls=1, max_gpu_seconds=600, retries=0, timeout=590, startup_timeout=120, work_cutoff=540,
               publication_cutoff=575, reservation_usd=RESERVE, projected_usd=round(600*RATES[gpu], 6))
    plan = dict(provider="modal", dry_run=True, jobs=[job], **manifest, bundle_sha256=sha(bundle/"bundle.json"))
    verify(bundle, plan)
    verified_inputs(bundle, source, job)
    write(target/"plan.json", plan)
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task")
    p.add_argument("--gpu", default="L4", choices=tuple(RATES))
    p.add_argument("--transfer", action="store_true", help="adapt only task.env and task.family to Kinetix")
    p.add_argument("--matched-control", action="store_true", help="stock H4 paired with the L40S disk run")
    p.add_argument("--free-disk", action="store_true", help="use the H4 correction from the paired GPU replay")
    p.add_argument("target", type=Path)
    a = p.parse_args()
    cache = Path("runs/cache-transfer" if a.transfer else "runs/cache-bench")
    if a.gpu == "H100":
        cache = Path("runs/cache-transfer-sm90")
    if a.free_disk:
        cache = Path("runs/cache-boundary")
    print(package(a.task, a.target, cache, transfer=a.transfer, free_disk=a.free_disk, matched_control=a.matched_control, gpu=a.gpu)["jobs"])
