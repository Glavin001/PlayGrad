"""Run one mixed epoch inside the local CPU supervisor deadline."""

import argparse
import sys
from pathlib import Path

from playgrad.supervisor import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        from playgrad.mixed import train

        if args.smoke:
            train(args.out, index=199120, count=4, steps=16)
        else:
            train(args.out)
        return
    command = [sys.executable, "-m", "scripts.mixed_epoch", str(args.out), "--worker"]
    if args.smoke:
        command.append("--smoke")
    print(run(command, args.out, max_seconds=300))


if __name__ == "__main__":
    main()
