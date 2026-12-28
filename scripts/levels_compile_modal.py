"""Compile NablaEngine's CUDA code for Kinetix levels on CPU machines, so that no GPU waits for the compiler.

Prints the reservation and does nothing without --execute. The libraries go to the cache that scripts/stability_modal.py reads.
"""
import argparse
import json
import os
import subprocess
import time

import modal

from_id = "im-03FMDmiIgscfEllz3oF1Zr"  # the image of scripts/stability_modal.py
CORES, GIB = 8, 24
RATE = (CORES * .0473 + GIB * .008) / 3600  # `modal billing rates`, 2026-12-28

app = modal.App("playgrad-stability")
volume = modal.Volume.from_name("playgrad-stability")


@app.function(image=modal.Image.from_id(from_id), cpu=CORES, memory=GIB * 1024, timeout=600, retries=0, volumes={"/vol": volume},
              restrict_modal_access=True)
def build(commit, levels, deadline):
    from concurrent.futures import ThreadPoolExecutor
    start = time.monotonic()
    env = {**os.environ, "DK_CACHE_DIR": "/vol/cache/engine", "DK_BUILD_JOBS": "2", "JAX_PLATFORMS": "cpu", "PYTHONPATH": "/work"}
    subprocess.run(["git", "fetch", "-q", "origin", commit], cwd="/work", check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", commit], cwd="/work", check=True)
    code = "import sys; from playgrad.levels import Level; from scripts.precompile import compile_model as c; print(c(sys.argv[1], Level(sys.argv[1]).model))"

    def one(name):
        left = deadline - (time.monotonic() - start)
        if left < 30:
            return print("not started", name, flush=True)
        try:
            r = subprocess.run(["/opt/playgrad/bin/python", "-c", code, name], cwd="/work", env=env, timeout=left, capture_output=True, text=True)
            print(r.stdout[-300:] if not r.returncode else name + r.stderr[-800:], flush=True)
        except subprocess.TimeoutExpired:
            print("deadline", name, flush=True)
        volume.commit()
    with ThreadPoolExecutor(CORES - 1) as pool:
        list(pool.map(one, levels))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit", required=True)
    p.add_argument("--levels", required=True, help="JSON: one list of levels per container")
    p.add_argument("--deadline", type=int, default=540)
    p.add_argument("--spent", type=float, required=True, help="spend since the $20 authorization")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if a.deadline > 540:
        raise SystemExit("Refused: the owner limits each job to ten minutes")
    groups = json.loads(a.levels)
    worst = len(groups) * (a.deadline + 60) * RATE
    print(json.dumps(dict(containers=len(groups), worst_case_usd=round(worst, 3))))
    if a.spent + worst > 20:
        raise SystemExit("Refused: the worst case exceeds the authorized budget")
    if a.execute:
        with app.run(detach=True):
            print([build.spawn(a.commit, g, a.deadline).object_id for g in groups])
