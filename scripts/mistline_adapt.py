"""Separate, exploratory target adaptation. Never run the frozen panel."""

import argparse
import base64
import gzip
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import time
from pathlib import Path

from scripts import mistline as v1
from scripts.visual_client import actor

PLAN = Path("scenarios/mistline-adaptation/protocol.json")
DEST = Path("reports/mistline-adaptation")
SOURCE = {"shared": "actor", "scratch": "initial"}
POINTS = (0, 200, 600, 1000)
TOTAL = POINTS[-1]
BOOT = 403901
BATCH = 200


def plan():
    original = v1.check()

    def panel(name, n):
        return [
            int(v1.sha(f"Mistline/exploration/ppo-v1/{name}/{i}".encode())[:8], 16)
            for i in range(n)
        ]

    train = panel("adapt", TOTAL // v1.TURNS)
    evaluate = panel("paired", 32)
    excluded = (
        set(original["evaluation_seeds"])
        | set(range(314000, 314024))
        | set(range(720000, 720100))
        | {13001}
    )
    if len(set(train + evaluate)) != len(train + evaluate) or excluded.intersection(
        train + evaluate
    ):
        raise ValueError("seed collision")
    files = [
        v1.LOCK,
        v1.OUT / "evaluation.json",
        v1.OUT / "episodes.json.gz",
        v1.GAME,
        Path("scripts/mistline_adapt.py"),
        Path("playgrad/mistline_ppo.py"),
        Path("playgrad/visual_loop.py"),
        Path("playgrad/ppo.py"),
        *[v1.PARENT / f"{s}.npz" for s in SOURCE.values()],
    ]
    if v1.digest(Path("playgrad/visual_loop.py")) != v1.digest(
        v1.PARENT / "visual_loop.py"
    ):
        raise ValueError("different RGB feature code")
    return {
        "purpose": "Separate exploratory adaptation. Original Mistline v1 evaluation remains frozen.",
        "inputs": "Original RGB and reset only. Scalar hit reward to PPO after sampling. Locked absolute controls.",
        "arms": SOURCE,
        "fresh_training": train,
        "fresh_evaluation": evaluate,
        "schedule": list(POINTS),
        "missing": [10000, 50000, 100000],
        "primary": "At least five hits in eight native turns. Compare normalized AUC over log(1 + target decisions).",
        "secondary": "Signals per episode. No checkpoint selection. Evaluate only after both arms finish.",
        "interval": "10000 paired scenario resamples within one training seed and one game. Conditional only.",
        "bootstrap_seed": BOOT,
        "optimizer": "5 full rollouts of 25 episodes each, 4 clipped PPO epochs per update, Adam 0.001, gradient norm cap 0.5, clip 0.2, gamma 0.99, lambda 0.95, linear value baseline, fixed Gaussian SD 0.15, Bernoulli clicks, RNG 402731.",
        "files": {str(p): v1.digest(p) for p in files},
    }


def verify():
    p = json.loads(PLAN.read_text())
    if p != plan():
        raise ValueError("adaptation lock mismatch")
    return p


def train(page, folder, seeds):
    cmd = [
        ".venv/bin/python",
        "-m",
        "playgrad.mistline_ppo",
        str(folder / "0.npz"),
        str(folder),
    ]
    start = time.monotonic()
    episodes, history = [], []
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "JAX_PLATFORMS": "cpu"},
    ) as worker:
        try:
            if worker.stdout.readline() != b"ready\n":
                raise RuntimeError("trainer did not start")
            for i, seed in enumerate(seeds, 1):
                page.evaluate("s=>mistline.reset(s)", seed)
                worker.stdin.write(b"R")
                turns = []
                for _ in range(v1.TURNS):
                    rgb = base64.b64decode(
                        page.evaluate("()=>mistline.rgb()"), validate=True
                    )
                    if len(rgb) != 224 * 126 * 3:
                        raise ValueError("unexpected RGB")
                    worker.stdin.write(rgb)
                    worker.stdin.flush()
                    decision = json.loads(worker.stdout.readline())
                    result = page.evaluate("a=>mistline.step(a)", decision)
                    worker.stdin.write(str(result["reward"]).encode())
                    worker.stdin.flush()
                    turns.append({"rgb": v1.sha(rgb), "action": decision, **result})
                episodes.append(
                    {
                        "seed": seed,
                        "turns": turns,
                        "score": result["score"],
                        "success": result["success"],
                    }
                )
                if i * v1.TURNS % BATCH == 0:
                    row = json.loads(worker.stdout.readline())
                    elapsed = time.monotonic() - start
                    history.append(dict(row, elapsed=elapsed))
                    if row["decisions"] != i * v1.TURNS or elapsed > 540:
                        raise RuntimeError("invalid update clock")
        finally:
            worker.stdin.close()
            if worker.wait(timeout=15):
                raise RuntimeError("PPO worker failed")
    return episodes, history


def area(values):
    times = list(map(math.log1p, POINTS))
    return (
        sum(
            (times[i] - times[i - 1]) * (values[i] + values[i - 1]) / 2
            for i in range(1, len(times))
        )
        / times[-1]
    )


def interval(values):
    rng = random.Random(BOOT)
    n = len(values)
    samples = sorted(sum(rng.choices(values, k=n)) / n for _ in range(10000))
    return {"mean": statistics.mean(values), "paired_95": [samples[249], samples[9749]]}


def summarize(logs):
    result = {}
    for k in ("success", "score"):
        curves = {}
        for arm in SOURCE:
            panels = logs["evaluation"][arm]
            rows = [
                [panels[str(n)][j][k] for n in POINTS] for j in range(len(panels["0"]))
            ]
            curves[arm] = [area(row) for row in rows]
            result.setdefault(arm, {})[k] = {
                "curve": [statistics.mean(c) for c in zip(*rows, strict=True)],
                "auc": statistics.mean(curves[arm]),
            }
        result[k + "_auc_shared_minus_scratch"] = interval(
            [a - b for a, b in zip(curves["shared"], curves["scratch"], strict=True)]
        )
    return result


def main(out):
    from playwright.sync_api import sync_playwright

    config = verify()
    out.mkdir(parents=True, exist_ok=False)
    logs = {"training": {}, "evaluation": {}}
    history = {}
    hashes = {}
    start = time.monotonic()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        page = browser.new_page(viewport={"width": 1152, "height": 850}, offline=True)
        page.goto(v1.GAME.resolve().as_uri())
        for arm, source in SOURCE.items():
            folder = out / arm
            folder.mkdir()
            shutil.copyfile(v1.PARENT / "visual_loop.py", folder / "visual_loop.py")
            shutil.copyfile(v1.PARENT / f"{source}.npz", folder / "0.npz")
            logs["training"][arm], history[arm] = train(
                page, folder, config["fresh_training"]
            )
            hashes[arm] = {
                str(n): v1.digest(folder / f"{n}.npz")
                for n in range(0, TOTAL + 1, BATCH)
            }
            print(arm, "trained", flush=True)
        train_seconds = time.monotonic() - start
        for arm in SOURCE:
            panels = logs["evaluation"][arm] = {}
            for n in POINTS:
                with actor(out / arm, "aim", 1, str(n)) as (act, _):
                    panels[str(n)] = [
                        v1.run(page, arm, seed, act, False)
                        for seed in config["fresh_evaluation"]
                    ]
            print(arm, "evaluated", flush=True)
        version = browser.version
        browser.close()
    verify()
    log = out / "episodes.json.gz"
    log.write_bytes(
        gzip.compress(
            json.dumps(logs, sort_keys=True, separators=(",", ":")).encode(), mtime=0
        )
    )
    result = {
        "training_seconds": train_seconds,
        "total_seconds": time.monotonic() - start,
        "browser": version,
        "training": history,
        "weights": hashes,
        "summary": summarize(logs),
        "transcript_sha256": v1.digest(log),
        "lock_sha256": v1.digest(PLAN),
        "source_seconds": json.loads((v1.PARENT / "evaluation.json").read_text())[
            "elapsed"
        ],
        "source_fit_seconds": json.loads((v1.PARENT / "fit.json").read_text())[
            "seconds"
        ],
    }
    v1.write(out / "results.json", result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    if args.lock:
        PLAN.parent.mkdir(parents=True, exist_ok=True)
        with PLAN.open("x") as f:
            json.dump(plan(), f, sort_keys=True, indent=2)
            f.write("\n")
    else:
        main(args.out)
