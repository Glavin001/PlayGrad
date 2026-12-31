"""Summarize kinetix.json files by the measures fixed in docs/stability-journal.md.

python -m playgrad.stability.summary FOLDER [--curves]
"""
import argparse
import json
from pathlib import Path
import sys


def measures(rows):
    """rows: one actor's checkpoints in original Kinetix, in training order."""
    win = [r["event"] == 1 for r in rows]
    first = win.index(True) if any(win) else None
    after = win[first + 1:] if first is not None else []
    late = rows[len(rows) // 2:]
    return dict(goal=sum(win) / len(win), first=None if first is None else rows[first]["update"],
                retained=sum(after) / len(after) if after else None,
                late_hazard=sum(r["event"] == -1 for r in late) / len(late),
                noisy=sum(r["noisy_goals"] for r in rows) / len(rows), final=rows[-1]["event"],
                updates=rows[-1]["update"])


def load(folder):
    """{(scene, arm, seed): (arm.json, kinetix.json)}"""
    out = {}
    for f in sorted(Path(folder).glob("*/kinetix.json")):
        if not (f.parent / "arm.json").exists():  # cut by the time limit after its last save
            print(f"Skipped, training did not finish: {f.parent.name}", file=sys.stderr)
            continue
        run = json.loads((f.parent / "arm.json").read_text())
        out[run["scene"], run["arm"], run["seed"]] = run, json.loads(f.read_text())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--curves", action="store_true")
    a = p.parse_args()
    show = lambda x: "-" if x is None else f"{x:.2f}" if isinstance(x, float) else str(x)  # noqa: E731
    print("| Scene | Arm | Seed | Goal, all checkpoints | First win | Kept after first win | Late hazard | Noisy goal | Last | Live goal |")
    print("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|")
    for (scene, arm, seed), (run, k) in load(a.folder).items():
        m = measures(k["ema"])
        print("|", " | ".join([scene, arm, *map(show, (seed, m["goal"], m["first"], m["retained"], m["late_hazard"],
                               m["noisy"], m["final"], measures(k["live"])["goal"]))]), "|")
        if a.curves:
            print("".join({1: "G", -1: "x", 0: "."}[r["event"]] for r in k["ema"]))
