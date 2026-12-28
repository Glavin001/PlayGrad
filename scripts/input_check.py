"""Would NablaPO's rounded regression copies distort these observations? CPU only, no simulator.

python -m scripts.input_check OBSERVATIONS.npz [--key NAME] [--eps 1e-8]
Takes a (states, inputs) array from real play. Reports the size of the normalized input, and of the error that bfloat16 storage
adds to it when the copies are rounded before a running normalizer. Without rounding or without that normalizer there is nothing to check.
"""
import argparse
from pathlib import Path

import numpy as np


def bf16(x):
    """float32 to bfloat16 and back, rounding to nearest even."""
    b = np.asarray(x, np.float32).view(np.uint32)
    return (((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


def check(obs, eps=1e-8):
    obs = np.asarray(obs, np.float32)
    mean, var = obs.astype(np.float64).mean(0), obs.astype(np.float64).var(0)
    fixed = np.ptp(obs, 0) == 0
    mean[fixed], var[fixed] = obs[0][fixed], 0.
    seen = lambda x: np.clip((x - mean) / np.sqrt(var + eps), -10, 10)  # noqa: E731
    x, error = seen(obs), seen(bf16(obs)) - seen(obs)
    size = lambda a: float(np.linalg.norm(a, axis=1).mean())  # noqa: E731
    return dict(inputs=obs.shape[1], never_change=int(fixed.sum()), never_change_and_rounded=int((fixed & (bf16(obs[0]) != obs[0])).sum()),
                signal=size(x), error=size(error), error_from_fixed=size(error[:, fixed]), ratio=size(error) / size(x))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--key", default="observations")
    p.add_argument("--eps", type=float, default=1e-8)
    a = p.parse_args()
    with np.load(a.file) as z:
        for k, v in check(z[a.key], a.eps).items():
            print(f"{k:26s} {v:.4g}")
