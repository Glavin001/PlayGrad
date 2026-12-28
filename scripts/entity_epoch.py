"""Supervised S/M/L uniform CPU pilot or read-only frozen actor replay."""

import argparse
import sys
from pathlib import Path

from playgrad.supervisor import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.worker or args.replay:
        from playgrad import entity_epoch

        if args.replay:
            print("development scenes replayed", entity_epoch.replay(args.out))
        else:
            entity_epoch.train(args.out)
    else:
        print(
            run(
                [
                    sys.executable,
                    "-m",
                    "scripts.entity_epoch",
                    str(args.out),
                    "--worker",
                ],
                args.out,
                max_seconds=300,
            )
        )


if __name__ == "__main__":
    main()
