"""Run the pinned forest --quick suite with host-built binaries and unmodified gates."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from playgrad.files import read, sha, write
from playgrad.supervisor import run


def check(target):
    root = Path.cwd()
    release = root/"release"
    spec = read("official.json")
    if os.environ.get("PLAYGRAD_CHECK") != "engine-quick" or spec["task"] != "forest-quick":
        raise RuntimeError("wrong verification package")
    for name, checksum in spec["libraries"].items():
        if sha(Path(os.environ["DK_CACHE_DIR"])/name) != checksum:
            raise RuntimeError("incorrect cached verification library")
    out = target/"quick"
    wrapper = Path("/tmp/verified_nvcc")
    shutil.copyfile(root/"scripts/verified_nvcc.py", wrapper)
    wrapper.chmod(0o755)
    env = dict(os.environ, PYTHONPATH=str(release/"src")+":"+str(release),
               NVCC=str(wrapper), PRECOMPILED=str(root/"precompiled"), PYTHON=sys.executable)
    command = ["bash", "scripts/verify.sh", "--engine", "forest", "--quick", str(out)]
    result = subprocess.run(command, cwd=release, env=env, capture_output=True, text=True)
    print(result.stdout, result.stderr, flush=True)
    gates = ("env","step_mf_s0","gradient_G0","robots_apollo","capability")
    passed = [line.split()[1] for line in result.stdout.splitlines() if line.startswith("PASS ")]
    complete = result.returncode == 0 and passed == list(gates) and "verify: PASS" in result.stdout
    write(target/"evaluation.json", dict(passed=passed, complete=complete, command=command,
          revision=spec["revision"], prebuilt=spec["libraries"], output=result.stdout))
    if not complete:
        raise RuntimeError("One or more upstream verification gates failed")


if __name__ == "__main__":
    out = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
    if out.parent != Path("/outputs") or out.name in ("", ".", ".."):
        raise ValueError("invalid run ID")
    if sys.argv[1:] == ["--child"]:
        check(out)
    else:
        left = int(float(os.environ["PLAYGRAD_DEADLINE"])-time.monotonic())
        run([sys.executable, __file__, "--child"], out, min(600, left))
