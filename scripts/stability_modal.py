"""Bounded Modal launcher for the stability study. Prints the reservation and does nothing without --execute.

Runs one ephemeral, detached app. Results go to the playgrad-stability volume. Jobs in one container run one
after another, so the compiled engine and programs are reused.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import modal

IMAGE = "im-03FMDmiIgscfEllz3oF1Zr"  # Dockerfile.modal at 196f408
RATE = (.74 + 4 * .0473 + 16 * .008) / 3600  # L4, 4 cores, 16 GiB. `modal billing rates`, 2026-12-28
BUDGET = 27.80  # authorized by the owner: 20 on 2026-12-28, counted from that point, then .40, 1, .60, .25, .10 and .05 on 2026-12-29, and .10, .30 and 5 on 2026-12-30

app = modal.App("playgrad-stability")
volume = modal.Volume.from_name("playgrad-stability")


@app.function(image=modal.Image.from_id(IMAGE), gpu="L4", cpu=4, memory=16384, timeout=600, retries=0,
              volumes={"/vol": volume}, restrict_modal_access=True)
def worker(commit, scene, jobs, updates, deadline, score=True):
    start, rows = time.monotonic(), []
    env = {**os.environ, "WANDB_MODE": "disabled", "MPLBACKEND": "Agg", "SDL_VIDEODRIVER": "dummy",
           "DK_CACHE_DIR": "/vol/cache/engine", "NABLAPO_JAX_CACHE": "/vol/cache/jax"}
    for key in ("JAX_PLATFORM_NAME", "JAX_PLATFORMS"):
        env.pop(key, None)

    def libraries(python):
        # As in modal_run.py. The hash-locked CUDA wheels come before the image's older toolkit libraries.
        root = Path(f"/opt/{python}/lib/python3.12/site-packages/nvidia")
        return ":".join([*(str(p) for p in sorted(root.glob("*/lib"))), *filter(None, env.get("LD_LIBRARY_PATH", "").split(":"))])

    def call(python, *args, path="/work", reserve=0):
        left = max(1, deadline - reserve - (time.monotonic() - start))
        return subprocess.run([f"/opt/{python}/bin/python", *args], cwd="/work", env={**env, "PYTHONPATH": path, "LD_LIBRARY_PATH": libraries(python)},
                              timeout=left, capture_output=True, text=True)

    subprocess.run(["git", "fetch", "-q", "origin", commit], cwd="/work", check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", commit], cwd="/work", check=True)
    for python in ("playgrad", "kinetix"):  # fail in seconds, not once per job
        r = call(python, "-c", "import jax; d = jax.devices()[0]; assert d.platform == 'gpu', d; print(d.device_kind)")
        print(python, r.stdout.strip(), r.stderr[-1500:] if r.returncode else "", flush=True)
        if r.returncode:
            return [dict(name=python, error=r.stderr[-1500:])]
    if jobs[0][0] == "ppo-score":  # ["ppo-score", RUN, ...]: one compilation for every run of a scene
        try:
            r = call("kinetix", "-m", "reference.ppo_score", *jobs[0][1:], "--scene", scene, "--batch", "32", path="/work:/work/upstream/Kinetix")
            print(r.stdout[-3000:], r.stderr[-1500:] if r.returncode else "", flush=True)
        except subprocess.TimeoutExpired as e:  # finished runs are saved
            print("deadline", (e.stdout or b"")[-3000:], flush=True)
        volume.commit()
        return
    if jobs[0][0] == "levels":  # ["levels", "kinetix" or "nabla", OUTPUT DIR, ARGUMENT, ...]: no training
        def check(names, simulator, out, flags):
            python, path = ("kinetix", "/work:/work/upstream/Kinetix") if simulator == "kinetix" else ("playgrad", "/work")
            left = deadline - 90 - (time.monotonic() - start)
            if left < 60:
                return print("not started", *names, flush=True)
            try:
                r = call(python, "-m", "reference.level_check", simulator, out, *names, *flags, "--seconds", str(left), path=path)
                print(r.stdout[-20000:], r.stderr[-1500:] if r.returncode else "", flush=True)
            except subprocess.TimeoutExpired as e:  # finished levels are saved
                print("deadline", *names, (e.stdout or b"")[-6000:], flush=True)
        for _, simulator, out, *rest in jobs:
            names = [x for x in rest if "/" in x]
            flags = [x for x in rest if x not in names]
            if simulator == "nabla":  # the engine holds one model per process
                from concurrent.futures import ThreadPoolExecutor
                env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
                with ThreadPoolExecutor(3) as pool:
                    list(pool.map(lambda x: check([x], simulator, out, flags), names))
            else:
                check(names, simulator, out, flags)
        volume.commit()
        return
    if jobs[0][0] == "engine":  # ["engine", OUTPUT DIR, LEVEL, ...]: the engine's steps and slopes, no training
        from concurrent.futures import ThreadPoolExecutor
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

        def probe(name):
            t = time.monotonic()
            try:
                r = call("playgrad", "-m", "reference.engine_probe", "play", jobs[0][1], name, reserve=20)
                print(name, round(time.monotonic() - t), "s", r.stdout[-300:], r.stderr[-1500:] if r.returncode else "", flush=True)
            except subprocess.TimeoutExpired:
                print("deadline", name, flush=True)
        with ThreadPoolExecutor(3) as pool:  # the engine holds one model per process
            list(pool.map(probe, jobs[0][2:]))
        volume.commit()
        return
    if jobs[0][0] == "noise":  # ["noise", "kinetix" or "nabla", OUTPUT, METHOD/SEED=RUN:UPDATE, ...]: evaluation only
        simulator, out, *runs = jobs[0][1:]
        python, path = ("kinetix", "/work:/work/upstream/Kinetix") if simulator == "kinetix" else ("playgrad", "/work")
        try:
            r = call(python, "-m", "reference.noise_test", simulator, scene, out, *runs, path=path)
            print(r.stdout[-6000:], r.stderr[-2500:] if r.returncode else "", flush=True)
        except subprocess.TimeoutExpired as e:  # finished policies are saved
            print("deadline", (e.stdout or b"")[-6000:], flush=True)
        volume.commit()
        return
    if jobs[0][0] == "starts":  # ["starts", OUTPUT, RUN, ...]: evaluation only
        out, *runs = jobs[0][1:]
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        r = call("kinetix", "-m", "reference.stability_score", *runs, "--scene", scene, "--starts", out, path="/work:/work/upstream/Kinetix")
        volume.commit()
        print(json.dumps(dict(name=out, returncode=r.returncode, tail=r.stderr[-1500:] if r.returncode else "")), flush=True)
        return r.returncode
    ppo = [j for j in jobs if j[0].startswith("ppo-")]  # ["ppo-jax2d", "ppo-nabla", "ppo-nabla-demo" or "ppo-nabla-demo-matched", SEED, UPDATES]
    jobs = [j for j in jobs if j not in ppo]
    for kind, seed, n in ppo:
        name = "-".join([scene.split("/")[1], kind, f"s{seed}"])
        out, t = f"/vol/{commit[:8]}/{name}", time.monotonic()
        left = deadline - 30 - (t - start)
        python, path = ("kinetix", "/work:/work/upstream/Kinetix") if kind == "ppo-jax2d" else ("playgrad", "/work")
        row = dict(name=name)
        try:
            r = call(python, "-m", "reference.ppo_study", kind[4:], scene, out, "--seed", str(seed), "--updates", str(n),
                     "--seconds", str(left - 15), path=path, reserve=15)
            row.update(train=r.returncode, train_s=time.monotonic() - t, tail=(r.stdout if not r.returncode else r.stderr)[-1500:])
        except subprocess.TimeoutExpired:
            row["error"] = "deadline"
        rows.append(row)
        volume.commit()
        print(json.dumps(row), flush=True)
    for arm, seed, *flags in jobs:
        name = "-".join([scene.split("/")[1], arm, f"s{seed}", *(f.strip("-") for f in flags)])
        out, row = f"/vol/{commit[:8]}/{name}", dict(name=name)
        t = time.monotonic()
        try:
            r = call("playgrad", "-m", "playgrad.stability.run", arm, scene, out, "--seed", str(seed),
                     "--updates", str(updates), *flags, reserve=160 if score and "-ppo-" not in name else 40)  # runs named -ppo- are not scored below
            row.update(train=r.returncode, train_s=time.monotonic() - t)
            if r.returncode:
                row["error"] = r.stderr[-3000:]
        except subprocess.TimeoutExpired:
            row["error"] = "deadline"
        rows.append(row)
        volume.commit()
        print(json.dumps(row), flush=True)
        if row.get("train"):
            break  # a broken job will not improve on the next seed
    runs = [f"/vol/{commit[:8]}/{r['name']}" for r in rows if "plain" not in r["name"] and "-ppo-" not in r["name"]]
    if not runs or not score:
        return rows
    r = call("kinetix", "-m", "reference.stability_score", *runs, "--scene", scene, path="/work:/work/upstream/Kinetix")
    rows.append(dict(name="kinetix", score=r.returncode, tail=(r.stdout + (r.stderr[-1500:] if r.returncode else ""))[-1500:]))
    volume.commit()
    print(json.dumps(rows[-1]), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commit", required=True)
    p.add_argument("--scene", default="l/h4_cartpole")
    p.add_argument("--jobs", required=True, help='JSON, e.g. [["upstream",0]]. One inner list per container with [[[...]]]')
    p.add_argument("--updates", type=int, default=4880)
    p.add_argument("--deadline", type=int, default=540, help="seconds per container. The owner limits a job to ten minutes")
    p.add_argument("--spent", type=float, required=True, help="spend since the $20 authorization, from the journal ledger")
    p.add_argument("--no-score", action="store_true", help="more training time. Score on CPU afterwards with reference.stability_score")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if a.deadline > 540:
        raise SystemExit("Refused: the owner limits each job to ten minutes")
    groups = json.loads(a.jobs)
    groups = groups if isinstance(groups[0][0], list) else [groups]
    worst = len(groups) * (a.deadline + 120) * RATE
    print(json.dumps(dict(containers=len(groups), worst_case_usd=round(worst, 3), rate_per_hour=round(RATE * 3600, 3))))
    if a.spent + worst > BUDGET:
        raise SystemExit("Refused: the worst case exceeds the authorized budget")
    if a.execute:
        with app.run(detach=True):
            print([worker.spawn(a.commit, a.scene, g, a.updates, a.deadline, not a.no_score).object_id for g in groups])
