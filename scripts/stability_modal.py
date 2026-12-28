"""Bounded Modal launcher for the stability study. Prints the reservation and does nothing without --execute.

Runs one ephemeral, detached app. Results go to the playgrad-stability volume. Jobs in one container run one
after another, so the compiled engine and programs are reused.
"""
import argparse
import json
import os
import subprocess
import time

import modal

IMAGE = "im-EZ4IJsl7hUxArnGtg9N46X"  # Dockerfile.modal at 196f408
RATE = (.74 + 4 * .0473 + 16 * .008) / 3600  # L4, 4 cores, 16 GiB. `modal billing rates`, 2026-12-28
BUDGET = 20.0  # authorized by the owner on 2026-12-28, counted from that point

app = modal.App("playgrad-stability")
volume = modal.Volume.from_name("playgrad-stability")


@app.function(image=modal.Image.from_id(IMAGE), gpu="L4", cpu=4, memory=16384, timeout=3600, retries=0,
              volumes={"/vol": volume}, restrict_modal_access=True, serialized=True)
def worker(commit, scene, jobs, updates, deadline):
    start, rows = time.monotonic(), []
    env = {**os.environ, "DK_CACHE_DIR": "/vol/cache/engine", "NABLAPO_JAX_CACHE": "/vol/cache/jax"}

    def call(python, *args, path="/work"):
        left = max(1, deadline - (time.monotonic() - start))
        return subprocess.run([f"/opt/{python}/bin/python", *args], cwd="/work", env={**env, "PYTHONPATH": path},
                              timeout=left, capture_output=True, text=True)

    subprocess.run(["git", "fetch", "-q", "origin", commit], cwd="/work", check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", commit], cwd="/work", check=True)
    for arm, seed, *flags in jobs:
        name = "-".join([scene.split("/")[1], arm, f"s{seed}", *(f.strip("-") for f in flags)])
        out, row = f"/vol/{commit[:8]}/{name}", dict(name=name)
        t = time.monotonic()
        try:
            r = call("playgrad", "-m", "playgrad.stability.run", arm, scene, out, "--seed", str(seed),
                     "--updates", str(updates), *flags)
            row.update(train=r.returncode, train_s=time.monotonic() - t)
            if r.returncode:
                row["error"] = r.stderr[-3000:]
            elif "--plain" not in flags:
                t = time.monotonic()
                r = call("kinetix", "-m", "reference.stability_score", out, "--scene", scene, path="/work:/work/upstream/Kinetix")
                row.update(score=r.returncode, score_s=time.monotonic() - t, tail=(r.stdout + r.stderr[-1500:])[-1500:])
        except subprocess.TimeoutExpired:
            row["error"] = "deadline"
        rows.append(row)
        volume.commit()
        print(json.dumps(row), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit", required=True)
    p.add_argument("--scene", default="l/h4_cartpole")
    p.add_argument("--jobs", required=True, help='JSON, e.g. [["upstream",0]]. One inner list per container with [[[...]]]')
    p.add_argument("--updates", type=int, default=4880)
    p.add_argument("--deadline", type=int, default=600, help="seconds per container")
    p.add_argument("--spent", type=float, required=True, help="spend since the $20 authorization, from the journal ledger")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    groups = json.loads(a.jobs)
    groups = groups if isinstance(groups[0][0], list) else [groups]
    worst = len(groups) * (a.deadline + 120) * RATE
    print(json.dumps(dict(containers=len(groups), worst_case_usd=round(worst, 3), rate_per_hour=round(RATE * 3600, 3))))
    if a.spent + worst > BUDGET:
        raise SystemExit("Refused: the worst case exceeds the authorized budget")
    if a.execute:
        with app.run(detach=True):
            print([worker.spawn(a.commit, a.scene, g, a.updates, a.deadline).object_id for g in groups])
