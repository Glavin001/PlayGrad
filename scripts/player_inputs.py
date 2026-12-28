"""Compare paused inputs against numeric state captured by the original GymEnv."""

import gzip
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

from playgrad.files import sha, write
from playgrad.player_episode import Episode
from reference.player_inputs import INVALID
from scripts.player_matrix import compare, project

ROOT = Path("reports/player-inputs")


def load(root=ROOT):
    return json.loads(gzip.decompress((root / "trace.json.gz").read_bytes()))


def check(trace, seed, env):
    task = "player1/" + trace["game"]
    rows = trace["rows"]
    assert len(rows) == len(trace["actions"]) + 1
    state = env.reset(seed)
    errors, failures, ticks = {}, [], []
    for i, expected in enumerate(rows):
        if i:
            try:
                state = env.step(trace["actions"][i - 1])
            except (ValueError, RuntimeError) as exc:
                failures.append({"step": i, "exception": str(exc)})
                break
        ticks.append(state["ticks"])
        actual = project(task, state, seed)
        if task.endswith("base_2d_drive_lane_collect"):
            actual["time"] = math.floor(actual["time"] + 0.5)
        issues = {}
        compare(expected, actual, "", errors, issues)
        if issues:
            failures.append({"step": i, "differences": list(issues.values())})
    invalid = []
    error_types = []
    if "invalid" in trace:
        env.reset(seed)
        for command, error in zip(
            trace.get("invalid_actions", INVALID), trace["invalid"], strict=True
        ):
            prev = deepcopy(env.state)
            try:
                env.step(command)
            except (ValueError, RuntimeError) as exc:
                local = type(exc).__name__
            else:
                local = None
            mismatch = {"command": command, "original": error, "local": local}
            if bool(local) != bool(error) or env.state != prev or env.count:
                invalid.append(mismatch)
            elif local != error:
                error_types.append(mismatch)
    return {
        "ticks": ticks,
        "max_errors": errors,
        "failures": failures,
        "invalid": invalid,
        "error_types": error_types,
    }


def check_all(root=ROOT):
    """Historical standalone replay, independent of the installed browser SDK."""
    saved = load(root)
    cases = {}
    for key, test in saved["traces"].items():
        if test["mode"] == "relative":
            env = Episode(
                "player1/" + test["game"],
                viewport=tuple(test["requested"]),
                errors="standalone",
            )
            cases[key] = check(test, saved["seed"], env)
            other = key.replace("/relative/", "/absolute/")
            cases[other] = check(saved["traces"][other], saved["seed"], env)
    return {
        "traces": cases,
        "commands": sum(len(row["actions"]) for row in saved["traces"].values()),
        "invalid_commands": sum(len(row.get("invalid", [])) for row in saved["traces"].values()),
        "accepted": sum(len(row["ticks"]) - 1 for row in cases.values()),
        "failed_rows": sum(len(row["failures"]) for row in cases.values()),
        "validation_differences": sum(len(row["invalid"]) for row in cases.values()),
        "exception_type_differences": sum(len(row["error_types"]) for row in cases.values()),
        "trace_sha256": sha(root / "trace.json.gz"),
        "commit": saved["commit"],
        "browser": saved["browser"],
    }


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    result = check_all(root)
    write(root / "comparison.json", result)
    print({k: v for k, v in result.items() if k != "traces"})
    for key, v in result["traces"].items():
        if v["failures"]:
            print(key, len(v["failures"]), str(v["failures"][0])[:225])
    if (
        result["failed_rows"]
        or result["validation_differences"]
        or result["exception_type_differences"]
        or result["commands"] != result["accepted"]
    ):
        raise SystemExit(1)
