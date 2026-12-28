"""Run one isolated local RGB pilot with a 540-second work budget."""

import argparse
import sys
from pathlib import Path

from playgrad.supervisor import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=94)
    args = p.parse_args()
    if not 1 <= args.steps <= 10000:
        p.error("Expected 1..10000 steps")
    command = [
        sys.executable,
        "-m",
        "playgrad.visual_train",
        str(args.dataset),
        str(args.out),
        str(args.seed),
        str(args.steps),
    ]
    print(run(command, args.out, max_seconds=600))
