"""Build the offline learning-curve explorer from verified summaries only."""

import argparse
import json
import math
from pathlib import Path

from playgrad.files import read, sha

TEMPLATE = Path(__file__).with_suffix(".html")
META = {
    "h4": ("H4 thrust aim", 32, 256, 32),
    "wheel": ("One-wheel car", 32, 128, 16),
    "arm": ("Left arm", 32, 128, 16),
    "original": ("Original PPO", 20, 2048, 0),
    "reinforce": ("REINFORCE", 32, 0, 0),
}
METHODS = {"nablapo", "ppo", "shac", "lr", "original", "reinforce"}


def entry(method, seed, status, **extra):
    if method not in METHODS or type(seed) is not int:
        raise ValueError("Unknown training method or seed")
    if status not in {
        "scored",
        "missing",
        "pending receipt",
        "awaiting scores",
        "invalid",
        "failed",
        "protocol violation",
        "timed out",
        "interrupted",
    }:
        status = "unavailable"
    return dict(method=method, seed=seed, status=status, **extra)


def summary(row, task, root):
    name, seed, status = row["method"], row["seed"], row["status"]
    timing = dict(
        process=row.get("process_s"),
        trainer=row.get("trainer_s", row.get("learner_s")),
        scoring=row.get("scoring_cpu_s", row.get("scoring_s")),
    )
    if status != "scored":
        return entry(name, seed, status, **timing)
    if task == "h4":
        wins, clock = row["wins"], row["elapsed_log_s"]
        series = root / row["curve"]
        if (
            not series.resolve().is_relative_to(root.resolve())
            or sha(series) != row["curve_sha256"]
        ):
            raise ValueError("H4 curve digest mismatch")
        stages = read(series)["stages"]
        if [s["fresh"]["successes"] for s in stages] != wins:
            raise ValueError("H4 score mismatch")
        returns = [s["fresh"]["average_score"] for s in stages]
    else:
        points = row["points"]
        if any(
            (p["update"], p["decisions"]) != (i, i * META[task][2]) for i, p in enumerate(points)
        ):
            raise ValueError("Nonconsecutive family updates")
        wins = [p["wins"] for p in points]
        clock = [p["log_s"] for p in points]
        returns = [p["score"] for p in points]
    return entry(name, seed, status, wins=wins, clock=clock, returns=returns, **timing)


def controls(root, data):
    source = root / "original-ppo-dense"
    if (source / "evaluation.json").exists():
        panel = read(source / "evaluation.json")
        if (
            panel["attempts"] != 20
            or panel["level"] != "s/h4_thrust_aim"
            or panel["evaluation_seed"] != 1
        ):
            raise ValueError("Original PPO panel drift")
        rows = panel["checkpoints"]
        if any((r["update"], r["decisions"]) != (i, i * 2048) for i, r in enumerate(rows)):
            raise ValueError("Original PPO cadence drift")
        wins = [round(r["episode_solve_rates"] * 20) for r in rows]
        data["original"]["runs"].append(
            entry(
                "original",
                read(source / "initial.json")["seed"],
                "scored",
                wins=wins,
                returns=[r["episode_returns"] for r in rows],
                clock=[r["train_s"] for r in rows],
                trainer=rows[-1]["train_s"],
                scoring=sum(r["eval_s"] for r in rows),
            )
        )
    source = root / "critic-free/dense"
    if (source / "evaluation.json").exists():
        panel, train = read(source / "evaluation.json"), read(source / "training.json")
        rows = panel["stages"]
        if (
            panel["cadence"] != "optimizer_steps"
            or panel["fresh_seed"] != 732255
            or panel["level"] != "s/h4_thrust_aim"
            or any(
                r["fresh"]["trials"] != 32 or r["optimizer_steps"] != i for i, r in enumerate(rows)
            )
        ):
            raise ValueError("REINFORCE panel drift")
        completed = [b for b in train["batches"] if not b["incomplete"]]
        ticks = [0] + [b["start"] + b["decisions"] for b in completed]
        if ticks != [r["decisions"] for r in rows]:
            raise ValueError("Unaligned optimizer updates")
        data["reinforce"]["runs"].append(
            entry(
                "reinforce",
                train["seed"],
                "scored",
                wins=[r["fresh"]["successes"] for r in rows],
                returns=[r["fresh"]["average_score"] for r in rows],
                clock=[0] + [b["elapsed_s"] for b in completed],
                decisions=ticks,
                trainer=train["elapsed_s"],
                scoring=panel["elapsed_s"],
            )
        )


def build(root=Path("reports")):
    data = {
        key: dict(title=title, trials=n, width=width, grid=grid, runs=[])
        for key, (title, n, width, grid) in META.items()
    }
    for file in ("summary.json", "family-summary.json"):
        source = root / "dense" / file
        if not source.exists():
            continue
        for row in read(source)["rows"]:
            task = "h4" if file == "summary.json" else row["task"]
            data[task]["runs"].append(summary(row, task, root))
    controls(root, data)
    for task, panel in data.items():
        seen = set()
        for run in panel["runs"]:
            key = run["method"], run["seed"]
            if key in seen:
                raise ValueError(f"Duplicate run {key}")
            seen.add(key)
            if run["status"] != "scored":
                continue
            wins, clock = run["wins"], run["clock"]
            expected = {"h4": 257, "wheel": 65, "arm": 65, "original": 33, "reinforce": 16}[task]
            if (
                len(wins) != expected
                or len(clock) != expected
                or len(run["returns"]) != expected
                or not all(map(math.isfinite, run["returns"]))
                or clock[0] != 0
                or any(type(w) is not int or not 0 <= w <= panel["trials"] for w in wins)
                or any(not math.isfinite(t) or t <= p for p, t in zip(clock, clock[1:]))
            ):
                raise ValueError(f"Invalid scored series {task} {key}")
    return data


def render(data):
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return TEMPLATE.read_text().replace("__CHECKPOINTS__", payload)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, default=Path("reports"))
    root = args.parse_args().root
    payload = build(root)
    (root / "dense.html").write_text(render(payload))
    for name, panel in payload.items():
        runs = panel["runs"]
        print(name, sum(r["status"] == "scored" for r in runs), "/", len(runs), "scored")
