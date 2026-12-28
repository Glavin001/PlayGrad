"""Build a pinned Kinetix-only JAX runtime on top of the existing Linux CUDA image."""
import argparse
import hashlib
import json
import shutil
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts.native_ppo_plan import FAMILIES, TASK, packages, wheel_entries
from playgrad.files import sha, read, write

RUNTIME = Path("runs/jax2d-gpu-deps")
PLUGINS = Path("locks/kinetix-original-gpu.txt")


def dependencies():
    base = packages("locks/cuda-linux-x86_64.txt")
    pinned = packages("locks/kinetix-linux-aarch64.txt")
    plugins = packages(PLUGINS)
    if set(plugins) != {"jax-cuda12-plugin", "jax-cuda12-pjrt"} or any(
            v.split()[0].split("==")[1] != "0.9.0"
            for v in (pinned["jax"], pinned["jaxlib"], *plugins.values())):
        raise ValueError("The original JAX and both CUDA plugins must match")
    return {k:v for k,v in pinned.items() if k in base and v.split()[0] != base[k].split()[0]} | plugins


def stage():
    if RUNTIME.exists():
        raise FileExistsError(RUNTIME)
    lock = Path("runs/kinetix-original-delta.txt")
    lock.write_text("".join(dependencies().values()))
    subprocess.run(["uv", "pip", "install", "--no-deps", "--require-hashes", "--python-platform",
                    "x86_64-unknown-linux-gnu", "--python-version","3.12","--target",str(RUNTIME),
                    "-r",str(lock)],check=True)


def pack(dest):
    with ZipFile(dest, "x") as archive:
        for entry,data in wheel_entries(RUNTIME,dependencies()):
            if entry in archive.NameToInfo:
                raise ValueError("Duplicate distribution path")
            archive.writestr(ZipInfo(entry),data,compress_type=ZIP_DEFLATED,compresslevel=2)
    print(dest, dest.stat().st_size, sha(dest))


def prepare(target, task=TASK):
    """Reuse the exact matched control manifest apart from the simulator and runtime."""
    from scripts.native_ppo_plan import package

    target = Path(target)
    target.mkdir(exist_ok=False, parents=True)
    folder = target/"bundle"
    # Never expose an executable native-training plan at the requested location.
    with TemporaryDirectory(dir=target) as tmp:
        plan = package(tmp, prefix=True, task=task)
        (Path(tmp)/"bundle").rename(folder)
    (folder/"bundle.json").unlink()
    spec = plan["official"]
    for name in ("key","library","sha256","engine_version"):
        del spec[name]
    for name in ("native_ppo_worker",):
        shutil.copyfile(f"scripts/{name}.py", folder/f"scripts/{name}.py")
    shutil.copyfile("scripts/original_ppo_worker.py",folder/"scripts/gpu_worker.py")
    shutil.copyfile(PLUGINS,folder/PLUGINS)
    pack(folder/"runtime.zip")
    spec.update(check="kinetix-jax2d-prefix",runtime_sha256=sha(folder/"runtime.zip"),
                trainer_sha256=sha(folder/"upstream/Kinetix/experiments/ppo.py"))
    write(folder/"official.json",spec)
    plan["jobs"][0]["check"] = spec["check"]
    write(target/"staged.json",plan)


def seal(target):
    from scripts.modal_run import verify,verified_inputs

    plan = read(target/"staged.json")
    bundle = target/"bundle"
    spec = plan["official"]
    if spec["runtime_sha256"] != sha(bundle/"runtime.zip") or plan["jobs"][0]["check"] != "kinetix-jax2d-prefix":
        raise ValueError("Wrong reference runtime")
    if (sha(bundle/"scripts/gpu_worker.py") != sha("scripts/original_ppo_worker.py")
            or sha(bundle/"scripts/native_ppo_worker.py") != sha("scripts/native_ppo_worker.py")
            or sha(bundle/PLUGINS) != sha(PLUGINS)):
        raise ValueError("Unverified original worker or lock")
    spec["launcher"] = sha("scripts/modal_run.py")
    write(bundle/"official.json",spec)
    files = {str(p.relative_to(bundle)):sha(p) for p in bundle.rglob("*") if p.is_file() and p.name != "bundle.json"}
    if any(files[k] != v for k,v in plan["files"].items() if k not in ("official.json","scripts/gpu_worker.py")):
        raise ValueError("Changed pinned PPO sources")
    plan.update(files=files,source_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    write(bundle/"bundle.json",{k:plan[k] for k in ("files","base_revision","levels","official","source_sha256")})
    plan["bundle_sha256"] = sha(bundle/"bundle.json")
    job = verify(bundle,plan)
    if verified_inputs(bundle,Path("runs/cache-transfer"),job):
        raise ValueError("Jax2D does not use a NablaEngine library")
    write(target/"plan.json",plan)
    print(plan["bundle_sha256"],job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage",action="store_true")
    group.add_argument("--pack",type=Path)
    group.add_argument("--prepare",type=Path)
    group.add_argument("--seal",type=Path)
    parser.add_argument("--task",choices=FAMILIES,default=TASK)
    args = parser.parse_args()
    if args.stage:
        stage()
    elif args.prepare:
        prepare(args.prepare, args.task)
    elif args.seal:
        seal(args.seal)
    else:
        pack(args.pack)
