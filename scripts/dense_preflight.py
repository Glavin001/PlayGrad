"""Test the dense training surface in isolation before staging. Full release verification is separate."""
import subprocess
import sys
from pathlib import Path
import jax
from playgrad.files import inventory,write
from playgrad.report import revision,tree_hash

TESTS = ("engine gpu_task native_rules native_trial ppo shac critic_replay h4_dense "
         "family_dense family_ppo family_task family_bundle supervisor modal_offline handoff").split()


def verify():
    start=tree_hash()
    subprocess.run(["bash","scripts/sources.sh"],check=True)
    inventory()
    if jax.default_backend()!="cpu":
        raise ValueError("Linux CPU preflight required")
    tests = [f"tests/test_{x}.py" for x in TESTS]
    result=subprocess.run([sys.executable,"-m","pytest","-q",*tests],stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,timeout=540)
    print(result.stdout)
    result.check_returncode()
    if any(word in result.stdout for word in ("skipped","xfailed")) or start!=tree_hash():
        raise RuntimeError("Incomplete verification or source drift")
    write(Path("runs/dense-preflight.json"),dict(passed=True,scope="dense physics and training",
          tests=tests,summary=result.stdout.splitlines()[-1],source_sha256=start,revision=revision()))


if __name__=="__main__":
    verify()
