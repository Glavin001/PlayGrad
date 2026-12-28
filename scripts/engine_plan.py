"""Prepare the release's forest quick protocol, with binaries built on the Mac."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from playgrad.files import read, sha, write
from scripts.modal_run import RATE, RESERVE, verify, verified_inputs
from scripts.verified_nvcc import provide

SOURCE = Path("upstream/NablaEngine-bench")
REV = "8050a65daa71fbbcfe84b1b74d85443c2db960fa"
PARTS = ("src", "scripts", "benchmarks/bench", "benchmarks/__init__.py",
         "benchmarks/data/mf_s0.npz", "benchmarks/data/truth/mf_s0.npz", "benchmarks/data/corpora.json",
         "fixtures/mjlab", "fixtures/robots/apollo", "fixtures/robots/results.json", "LICENSE", "NOTICE")
FILES = ("Dockerfile.cuda","locks/sources.txt","locks/cuda-linux-x86_64.txt","scripts/sources.sh",
         "fixtures/h4.xml","scripts/precompile.py","playgrad/__init__.py","playgrad/files.py",
         "playgrad/supervisor.py","scripts/verified_nvcc.py","scripts/engine_compile.py")


def git(path, *args):
    return subprocess.check_output(["git","-C",path,*args],text=True).strip()


def package(target, cache=Path("runs/cache-quick")):
    if git(SOURCE,"rev-parse","HEAD") != REV or git(SOURCE,"status","--porcelain"):
        raise ValueError("wrong engine source")
    release = read("reports/official/engine/release-capability.json")
    if not release["pass"] or release["provenance"]["nablaengine"]["commit"] != REV[:7]:
        raise ValueError("missing upstream CPU qualification")
    inputs = {file:Path(file) for file in FILES}
    inputs["scripts/gpu_worker.py"] = Path("scripts/engine_worker.py")
    for name in git(SOURCE, "ls-files", "--", *PARTS).splitlines():
        inputs["release/"+name] = SOURCE/name
    builds = {name:read(cache/(name+".json")) for name in ("kernel","step","g1","apollo")}
    for name in ("kernel","step"):
        info = builds[name]
        with tempfile.TemporaryDirectory() as tmp:
            if provide(cache, [*info["flags"], str(Path(tmp)/name),str(cache/(name+".cu"))]) != name:
                raise ValueError("wrong generated source")
        for ext in ("",".json"):
            inputs["precompiled/"+name+ext] = cache/(name+ext)
    spec = dict(task="forest-quick", gpu="L4", revision=REV, launcher=sha("scripts/modal_run.py"),
                libraries={builds[k]["file"]:builds[k]["sha256"] for k in ("g1","apollo")})
    bundle = target/"bundle"
    bundle.mkdir(parents=True, exist_ok=False)
    for name, src in inputs.items():
        if src.is_symlink():
            raise ValueError(name)
        (bundle/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src,bundle/name)
    write(bundle/"official.json",spec)
    files = {name:sha(bundle/name) for name in (*inputs, "official.json")}
    manifest = dict(files=files, base_revision=git(".","rev-parse","HEAD"), levels=[], official=spec,
                    source_sha256=sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())
    write(bundle/"bundle.json",manifest)
    job = dict(check="engine-quick", engine="control", task="forest-quick", gpu="L4", cpu=4, memory_mib=16384,
               max_calls=1, max_gpu_seconds=600, retries=0, timeout=590, startup_timeout=120, work_cutoff=540,
               publication_cutoff=575, reservation_usd=RESERVE, projected_usd=round(600*RATE, 6))
    plan = dict(provider="modal", dry_run=True, jobs=[job], **manifest, bundle_sha256=sha(bundle/"bundle.json"))
    verify(bundle,plan)
    verified_inputs(bundle,cache,job)
    write(target/"plan.json",plan)
    write(Path("reports/official/engine/builds.json"),builds)
    return job


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", type=Path)
    print(package(cli.parse_args().target))
