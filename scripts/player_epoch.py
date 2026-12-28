"""Supervised local training for a single Player-1 game or the panel."""

import argparse
import sys
from pathlib import Path

from playgrad.supervisor import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--task", action="append")
    parser.add_argument("--seed", type=int, default=42103)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        from playgrad import player_epoch, player_policy

        tasks = args.task or list(player_policy.TASKS)
        if len(set(tasks)) != len(tasks) or not set(tasks) <= set(player_policy.TASKS):
            parser.error("expected unique player1/ game IDs")
        return player_epoch.train(args.out, tasks, args.seed)
    cmd = [
        sys.executable,
        "-m",
        "scripts.player_epoch",
        str(args.out),
        "--worker",
        "--seed",
        str(args.seed),
    ]
    for task in args.task or []:
        cmd.extend(["--task", task])
    print(run(cmd, args.out, max_seconds=420))


if __name__ == "__main__":
    main()
