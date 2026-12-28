"""Balanced RGB imitation with one shared hidden layer and output matrix."""

import shutil
import time
from pathlib import Path

import numpy as np

from playgrad.files import read, write
from playgrad.visual_loop import SHAPE, SHAPES, History, forward

SEED = 40139
STEPS = 900


def train(out):
    start = time.monotonic()
    rng = np.random.default_rng(SEED)
    p = {
        k: rng.normal(0, 0.12, s).astype(np.float32)
        if len(s) > 1
        else np.zeros(s, np.float32)
        for k, s in SHAPES.items()
    }
    shutil.copyfile(Path("playgrad/visual_loop.py"), out / "visual_loop.py")
    np.savez(out / "initial.npz", **p)
    with np.load(out / "h4-labels.npz", allow_pickle=False) as demos:
        xh, yh = demos["x"], demos["y"]
    rgb = np.fromfile(out / "gallery.rgb", np.uint8).reshape(-1, *SHAPE["aim"])
    xa = History("aim").encode(rgb)
    ya = np.float32(read(out / "gallery-labels.json"))
    moment = {k: np.zeros_like(v) for k, v in p.items()}
    variance = {k: np.zeros_like(v) for k, v in p.items()}
    curve = []
    batch = 64
    for step in range(1, STEPS + 1):
        i = rng.integers(len(xh), size=batch)
        j = rng.integers(len(xa), size=batch)
        x = np.concatenate([xh[i], xa[j]])
        hidden, y = forward(p, x)
        h = y[:batch, 0] - yh[i]
        delta = y[batch:, :2] - ya[j, :2]
        logits = y[batch:, 2]
        bce = np.logaddexp(0.0, logits) - logits * ya[j, 2]
        if step in (1, 10) or step % 100 == 0:
            curve.append(
                {
                    "step": step,
                    "h4_mse": float(np.mean(h**2)),
                    "aim_mse": float(np.mean(delta**2)),
                    "click_bce": float(np.mean(bce)),
                }
            )
        grad = np.zeros_like(y)
        grad[:batch, 0] = h / batch
        grad[batch:, :2] = delta / (2 * batch)
        grad[batch:, 2] = 0.05 * (1 / (1 + np.exp(-logits)) - ya[j, 2]) / (2 * batch)
        dz = (grad @ p["head"].T) * (1 - hidden**2)
        g = {
            "head": hidden.T @ grad,
            "offset": grad.sum(0),
            "encoder": x.T @ dz,
            "bias": dz.sum(0),
        }
        for k, a in p.items():
            moment[k] = 0.9 * moment[k] + 0.1 * g[k]
            variance[k] = 0.999 * variance[k] + 0.001 * g[k] ** 2
            a -= (
                0.003
                * (moment[k] / (1 - 0.9**step))
                / (np.sqrt(variance[k] / (1 - 0.999**step)) + 1e-8)
            )
    np.savez(out / "actor.npz", **p)
    summary = {
        "samples_per_task_per_update": batch,
        "parameters": sum(v.size for v in p.values()),
        "seed": SEED,
        "curve": curve,
        "gallery_labels": len(ya),
        "h4_labels": len(yh),
        "seconds": time.monotonic() - start,
    }
    write(out / "fit.json", summary)
    print("Trained", curve[-1], summary["seconds"], flush=True)


if __name__ == "__main__":
    import sys

    train(Path(sys.argv[1]))
