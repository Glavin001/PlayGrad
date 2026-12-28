"""Replay existing native wins on the default scalar MuJoCo port, without feedback."""

import argparse
import subprocess
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from playgrad import runtime
from playgrad.files import read, sha, write
from playgrad.levels import Level
from scripts.kinetix_matrix_policy import signature
from scripts.positive_cases import AGENTS, ATTEMPTS
from scripts.positive_planar import (
    CAMERA,
    PRIOR,
    ROOT,
    check_reset,
    execute,
    original_schedules,
)
from scripts.positive_sfl import live_wins

ORIGINAL = Path("reports/kinetix_sfl_original.json")
PINBALL = "l/hard_pinball"


def author_inventory(revision):
    """Inspect tracked upstream files, independent of local Python caches."""
    repo = Path("upstream/Kinetix")

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != revision or git("status", "--porcelain"):
        raise ValueError("Expected the unchanged pinned Kinetix checkout")
    files = git("ls-files").splitlines()
    scenes = sorted(p for p in files if p.endswith(".json"))
    inventory = read("locks/inventory.json")["level_files"]
    if scenes != sorted("kinetix/levels/" + p for p in inventory):
        raise ValueError("Unexpected upstream JSON data")
    fields = sorted({k for path in scenes for k in read(repo / path)})
    return {
        "revision": revision,
        "tracked_formats": dict(Counter(Path(p).suffix or "none" for p in files)),
        "examples": [p for p in files if p.startswith("examples/")],
        "level_json_fields": fields,
        "level_files": len(scenes),
    }


def pinball_wins(root, archived):
    trace = read(root / "native.json")
    if (
        trace["level"] != PINBALL
        or trace["key"] != archived["prng_key"]
        or trace["archive_sha256"] != sha(root / "actions.npz")
        or any(sha(p) != v for p, v in trace["sources"].items())
    ):
        raise ValueError("Native action source drift")
    wins, unconfirmed = [], set()
    with np.load(root / "actions.npz", allow_pickle=False) as data:
        for agent in AGENTS:
            actions = data[agent]
            row = trace["agents"][agent]
            ref = row["continuous"]
            count = archived["agents"][agent]["wins_by_id"][PINBALL]["original"]
            if (
                actions.shape != (ATTEMPTS, 256, 6)
                or signature(actions) != ref["actions_sha256"]
                or row["archived_wins"] != count
                or len(row["discrete_wins"]) != count
                or row["batch_size"] != 40
            ):
                raise ValueError("SFL recovery differs from the archived evaluation")
            for i in row["discrete_wins"]:
                length = row["available_decisions"][i]
                if (
                    i not in ref["wins"]
                    or i in ref["unfinished"]
                    or ref["steps"][i] != length
                ):
                    # Keep the port attempt for diagnosis but withhold credit if
                    # the canonical continuous replay lost the original goal.
                    unconfirmed.add((agent, i))
                wins.append((agent, i, actions[i, :length], length, ref["return"][i]))
    return wins, unconfirmed


def trace_example(name, result, actions):
    task = "kinetix/" + name
    initial = runtime.reset(task)
    prefix = actions[: result["port_steps"]].tolist()
    state = runtime.replay(task, initial, prefix)[-1]
    if (
        state["event"] != 1
        or not state["terminated"]
        or abs(state["score"] - result["port_return"]) > 1.0e-5
    ):
        raise ValueError("Scalar runtime replay failed")
    return {
        "task": task,
        "state": initial,
        "actions": prefix,
        "original_actions": actions[: result["original_steps"]].tolist(),
        "result": result,
    }


def summarize(root, out):
    prior = read(PRIOR / "summary.json")
    gap = prior["misses"]
    panel = read("reports/kinetix_matrix_long.json")["levels"]
    original = read(ORIGINAL)
    if gap != [n for n, row in prior["levels"].items() if not row["example"]]:
        raise ValueError("Missing controls inventory drift")
    if (
        sha(CAMERA / "probes.npz")
        != read(CAMERA / "measurements.json")["probes_sha256"]
    ):
        raise ValueError("Changed initial states")
    candidates = original_schedules(ROOT)
    unicycle, controls = live_wins(ROOT)
    candidates[unicycle].extend(("sfl-1m-envs", *row[1:]) for row in controls)
    pinball, unconfirmed = pinball_wins(root, original)
    candidates[PINBALL].extend(pinball)
    results = {}
    with np.load(CAMERA / "probes.npz", allow_pickle=False) as z:
        for name in gap:
            level = Level(name)
            totals = {
                agent: original["agents"][agent]["wins_by_id"][name]["original"]
                for agent in AGENTS
            }
            commands = candidates.get(name, [])
            row = results[name] = {
                "reset_qv_sha256": check_reset(level, z, name),
                "native_sfl_wins": totals,
                "earlier_panel_original_only": panel[name]["original_only"],
                "cases": [],
                "example": None,
            }
            for agent, count in totals.items():
                if count != sum(c[0] == agent for c in commands):
                    raise ValueError("Unaccounted native policy win")
            for case in commands:
                result = execute(level, *case)
                result["port_steps"] = result.pop("planar_steps")
                result["port_return"] = result.pop("planar_return")
                result["original_goal_confirmed"] = (
                    name != PINBALL or case[:2] not in unconfirmed
                )
                result["shared_goal"] = (
                    result["original_goal_confirmed"] and result["outcome"] == "goal"
                )
                result["same_goal_step"] &= result["original_goal_confirmed"]
                row["cases"].append(result)
                if result["shared_goal"] and row["example"] is None:
                    path = Path("examples") / (name + ".json")
                    write(out / path, trace_example(name, result, case[2]))
                    row["example"] = {"path": str(path), "sha256": sha(out / path)}
    additions = [n for n, r in results.items() if r["example"]]
    records = [case for r in results.values() for case in r["cases"]]
    evidence = [
        PRIOR / "summary.json",
        "reports/kinetix_matrix_long.json",
        ORIGINAL,
        ROOT / "original.json",
        ROOT / "inputs.json",
        ROOT / "live.json",
        CAMERA / "probes.npz",
        "playgrad/levels.py",
        "scripts/positive_planar.py",
        "scripts/positive_sfl.py",
        "scripts/positive_default.py",
        "upstream/Kinetix/configs/env/entity.yaml",
        "upstream/Kinetix/kinetix/util/config.py",
        "upstream/Kinetix/kinetix/environment/utils.py",
        "upstream/Kinetix/README.md",
        "upstream/Kinetix/examples/example_premade_level_replay.py",
    ]
    summary = {
        "mujoco": mujoco.__version__,
        "upstream": author_inventory(original["kinetix_commit"]),
        "backend": "default scalar Level",
        "new_shared": additions,
        "remaining": [n for n in gap if n not in additions],
        "levels": results,
        "native_sha256": sha(root / "native.json"),
        "sources": {str(p): sha(p) for p in evidence},
        "shared_prefixes": sum(r["shared_goal"] for r in records),
        "confirmed_original_wins": sum(r["original_goal_confirmed"] for r in records),
        "shared_same_step": sum(r["same_goal_step"] for r in records),
        "checked_prefixes": len(records),
        "scope": "Outcome-selected open-loop controls only. No solve-rate or transfer estimate.",
    }
    write(out / "summary.json", summary)
    print({k: v for k, v in summary.items() if k not in ("levels", "sources")})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    destination = args.out or args.native
    if (destination / "summary.json").exists() or (destination / "examples").exists():
        raise FileExistsError(destination)
    summarize(args.native, destination)
