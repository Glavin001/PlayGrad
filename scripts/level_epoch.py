"""Single-level diagnostics, isolated from procedural training and blind scoring."""

import argparse
import sys
from pathlib import Path

from playgrad.supervisor import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int, default=42103)
    parser.add_argument("--smoke-all", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.replay:
        if args.smoke_all or args.worker:
            parser.error("replay requires an existing run")
        from playgrad.level_epoch import replay

        print(replay(args.out, args.task))
        return
    if bool(args.task) == args.smoke_all:
        parser.error("select one --task or request the diagnostic --smoke-all")
    if args.worker:
        from playgrad import level_epoch

        if args.smoke_all:
            level_epoch.smoke(args.out, args.seed)
        else:
            level_epoch.train_one(args.out, args.task, args.seed)
        return
    cmd = [
        sys.executable,
        "-m",
        "scripts.level_epoch",
        str(args.out),
        "--worker",
        "--seed",
        str(args.seed),
    ]
    cmd += ["--smoke-all"] if args.smoke_all else ["--task", args.task]
    print(run(cmd, args.out, max_seconds=300))


if __name__ == "__main__":
    main()
