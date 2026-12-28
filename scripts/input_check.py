"""Would NablaPO's rounded regression copies distort these observations? CPU only, no simulator.

python -m scripts.input_check OBSERVATIONS.npz [--key NAME] [--eps 1e-8]
Takes a (states, inputs) array from real play. Training runs the same check by itself, see playgrad/inputs.py.
"""
import argparse
from pathlib import Path

import numpy as np

from playgrad.inputs import LIMIT, check

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--key", default="observations")
    p.add_argument("--eps", type=float, default=1e-8)
    a = p.parse_args()
    with np.load(a.file) as z:
        report = check(z[a.key], a.eps)
    for k, v in report.items():
        print(f"{k:26s} {v:.4g}")
    print("WARNING: rounded copies would distort these inputs" if report["ratio"] > LIMIT else "ok")
