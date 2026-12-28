"""Freeze one binary choice at each historical update, using CPU MuJoCo only."""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from playgrad.files import read, sha, write
from playgrad.levels import ThrustLevel
from playgrad.physics import LEVEL

SOURCE = Path("reports/critic-historical")
OUT = Path("reports/acceptance")
SEED = 931277
N = 16
UPDATES = tuple(range(129, 145))


def gaps(update):
    if update not in UPDATES:
        raise ValueError("Unknown historical update")
    rng = np.random.default_rng(np.random.SeedSequence([SEED, update]))
    return rng.uniform(0.55, 1.55, N).astype(np.float32)


def choose(before, after):
    if len(before) != len(after) or not before:
        raise ValueError("Invalid pair count")
    differences = []
    lost = []
    gained = []
    for j, (a, b) in enumerate(zip(before, after, strict=True)):
        if a["gap"] != b["gap"]:
            raise ValueError("Different starts")
        differences.append(b["score"] - a["score"])
        if a["event"] == 1 and b["event"] != 1:
            lost.append(j)
        if a["event"] != 1 and b["event"] == 1:
            gained.append(j)
    if not np.isfinite(differences).all():
        raise ValueError("Nonfinite score")
    change = float(np.mean(differences))
    return {
        "delta": change,
        "lost": lost,
        "gained": gained,
        "choice": "actual" if change > 0 and not lost else "base",
    }


def actor(z, name):
    mean, var = (z[f"{name}/['obs_norm'][{j}]"] for j in range(2))
    layers = [tuple(z[f"{name}/['net'][{i}][{j}]"] for j in range(2)) for i in range(3)]
    scale = np.sqrt(var + 1.0e-8)

    def predict(q, v):
        x = np.float32([q[0] - q[6], q[1] - q[7], v[0] - v[6], v[1] - v[7]])
        x = np.clip((x - mean) / scale, -10.0, 10.0)
        for i, (w, b) in enumerate(layers):
            x = x @ w + b
            if i < 2:
                x = x * np.exp(-np.logaddexp(0.0, -x))
        return float((np.clip(x[0], -1.0, 1.0) + 1.0) * 0.5)

    return predict


def evaluate(sim, policy, gap):
    state = sim.reset(float(gap))
    while not (state["terminated"] or state["truncated"]):
        strength = policy(state["q"], state["v"])
        state = sim.step(state, [0, 0, 0, 0, strength, 0])
    return {
        "gap": float(gap),
        "event": int(state["event"]),
        "score": float(state["score"]),
        "steps": int(state["step"]),
    }


def freeze(out):
    """This stage has no dependency on any evaluation trajectories or starts."""
    if (out / "selection.json").exists():
        raise FileExistsError("Choose a new directory for a separate reproduction")
    start = time.monotonic()
    cpu = time.process_time()
    steps = read(SOURCE / "steps.json")
    if tuple(r["update"] for r in steps["rows"]) != UPDATES:
        raise ValueError("Missing update")
    sim = ThrustLevel(LEVEL, scene=read("fixtures/h4-scene.json"))
    stages = []
    for info in steps["rows"]:
        u = info["update"]
        path = SOURCE / f"actors_{u:06d}.npz"
        if sha(path) != info["sha256"]:
            raise ValueError("Actor integrity error")
        with np.load(path, allow_pickle=False) as z:
            actors = {k: actor(z, k) for k in ("base", "actual")}
        starts = gaps(u)
        pair = {
            k: [evaluate(sim, policy, g) for g in starts]
            for k, policy in actors.items()
        }
        choice = choose(pair["base"], pair["actual"])
        stages.append({"update": u, "actors": info["sha256"], **pair, **choice})
    records = [r for stage in stages for k in ("base", "actual") for r in stage[k]]
    result = {
        "seed": SEED,
        "starts_per_update": N,
        "method": "paired native score increase with zero lost wins",
        "inputs": {
            str(p): sha(p)
            for p in (
                "scripts/h4_accept.py",
                "playgrad/levels.py",
                "playgrad/overlaps.py",
                "fixtures/h4-scene.json",
                SOURCE / "steps.json",
            )
        },
        "backend": "mujoco_cpu",
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "episodes": len(records),
        "decisions": sum(r["steps"] for r in records),
        "physics_steps": sum(r["steps"] for r in records)
        * int(sim.fixed["frame_skip"]),
        "rows": stages,
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "selection.json").open("x") as stream:
        json.dump(
            result, stream, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        stream.write("\n")
    cost = {
        "elapsed_s": time.monotonic() - start,
        "cpu_s": time.process_time() - cpu,
        "selection_sha256": sha(out / "selection.json"),
    }
    write(out / "cost.json", cost)
    print(result["episodes"], result["decisions"], cost, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=OUT)
    freeze(p.parse_args().out)
