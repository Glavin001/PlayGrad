"""Collect pre-action RGB and separate teacher labels for the four pilot decisions."""

import argparse
import hashlib
import json
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from playgrad import inference, runtime
from playgrad.files import sha, write
from playgrad.pixels import Renderer, config

PILOTS = (runtime.THRUST, runtime.AIM2D, runtime.AIM, runtime.CRAFT)
SPLITS = ("train", "adapt", "test")


@lru_cache
def thrust_teacher():
    return inference.load("reports/pilot/thrust", 128)


def sample(task, seed):
    """Return the exact decision boundary plus teacher data kept off the pixel path."""
    if task == runtime.THRUST:
        gap = random.Random(seed).uniform(0.55, 1.55)
        state = runtime.thrust().reset(gap)
        power = (float(thrust_teacher()(np.array([[gap]]))[0, 0]) + 1) / 2
        return state, {"gap": gap, "action": [0, 0, 0, 0, power, 0], "step": 0}
    state = runtime.reset(task, seed)
    if task == runtime.AIM2D:
        dx, dy = [
            (t - u) * 1000 / d
            for t, u, d in zip(state["target"], state["cursor"], (1138, 640))
        ]
    elif task == runtime.AIM:
        x, y, r = state["projection"]
        if not (r > 0 and r <= x <= 960 - r and r <= y <= 540 - r):
            return None
        dx, dy = [
            (t - u) / gain
            for t, u, gain in zip(
                state["target"], state["view"], (0.00196 * 0.822, -0.00196 * 0.463)
            )
        ]
    elif task == runtime.CRAFT:
        if not state["grid_size"]:
            return None
        state = runtime.step(task, state, {"kind": "book_toggle"})
        return state, {"action": state["book"].index(state["request"]), "step": 1}
    else:
        raise ValueError(task)
    if abs(dx) > 1000 or abs(dy) > 1000:
        return None
    return state, {"action": [dx, dy, 1], "step": 0}


def collect(out, counts, seed_offset=500000):
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    frames = []
    seen = set()
    stats = {}
    with Renderer() as renderer:
        chromium = renderer.chromium
        for i, task in enumerate(PILOTS):
            for j, (split, n) in enumerate(zip(SPLITS, counts)):
                seed = (i + 1) * 10_000_000 + (j + 1) * 1_000_000 + seed_offset
                info = stats.setdefault(task, {})[split] = {
                    "rows": 0,
                    "filtered": 0,
                    "duplicates": 0,
                }
                while info["rows"] < n:
                    batch = []
                    while len(batch) < min(24, n - info["rows"]):
                        if sum(info.values()) > n * 32:
                            raise RuntimeError(
                                f"insufficient distinct observations for {task}"
                            )
                        seed += 1
                        case = sample(task, seed)
                        if case is None:
                            info["filtered"] += 1
                            continue
                        state, label = case
                        batch.append(
                            (
                                state,
                                {"task": task, "seed": seed, "split": split, **label},
                            )
                        )
                    rgb = renderer.frames(
                        task, [s for s, _ in batch], book=task == runtime.CRAFT
                    )
                    for frame, (_, label) in zip(rgb, batch):
                        key = hashlib.sha256(frame).hexdigest()
                        if key in seen:
                            info["duplicates"] += 1
                            continue
                        seen.add(key)
                        rows.append({"index": len(frames), "rgb_sha256": key, **label})
                        frames.append(frame)
                        info["rows"] += 1
                print(task, split, info, flush=True)
    np.savez(out / "frames.npz", rgb=np.stack(frames))
    with (out / "labels.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    manifest = {
        "chromium": chromium,
        "seed_offset": seed_offset,
        "elapsed_seconds": time.monotonic() - started,
        "stats": stats,
        "frame_shape": [96, 96, 3],
        "dtype": "uint8",
        "batch_layout": "NHWC",
        "rendering": {task: config(task) for task in PILOTS},
        "resize": "High-quality browser drawImage, stretched full canvas except craft.",
        "recipe_view": "Open book only. Public request card at x32 y0 and up to 15 cards below in 3 columns, 32x16 each. No answer highlight.",
        "selection": "Grid requests only. Fully visible aim targets reachable in one decision. Exact RGB duplicates removed globally.",
        "source_sha256": {
            p: sha(p)
            for p in (
                "scripts/pixels.py",
                "playgrad/pixels.py",
                "playgrad/viewer.html",
                "playgrad/twod/renderer.js",
                "playgrad/threed/renderer.js",
                "reports/pilot/thrust/ckpt/actor_000128.npz",
            )
        },
        "labels": "Relative aim to center, open-book index, or saved state-conditioned h4 teacher at reset. Reuse the h4 action to termination.",
        "sha256": {p: sha(out / p) for p in ("frames.npz", "labels.jsonl")},
    }
    write(out / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/pixels"))
    parser.add_argument("--counts", type=int, nargs=3, default=[256, 32, 100])
    parser.add_argument("--seed-offset", type=int, default=500000)
    args = parser.parse_args()
    if not all(1 <= n <= 10_000 for n in args.counts):
        parser.error("Expected 1 to 10000 examples per task and split")
    if not 0 <= args.seed_offset <= 600000:
        parser.error("Seed offset must be in [0,600000]")
    collect(args.out, args.counts, args.seed_offset)
