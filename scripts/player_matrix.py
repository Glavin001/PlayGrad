"""Compare all short Player-1 Gym traces with the public runtime.

Input files contain original browser state projections, action scripts and
seed values only. Failures include the first differing field and shortest
reproducing prefix. Report every ID, including malformed or missing fixtures.
"""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from playgrad import runtime
from playgrad.files import sha, write
from reference.player_matrix import DEFAULT, MODES, SEEDS

TOLERANCE = 1e-5
TASKS = tuple(task for task in runtime.TASKS if task.startswith("player1/"))
DISCRETE = {
    "seed",
    "hits",
    "shots",
    "completed",
    "invalid",
    "round",
    "cursor_count",
    "id",
    "count",
    "lane",
    "direction_changes",
    "shots_fired",
    "attacks",
    "magazine_ammo",
    "reserve_ammo",
}


def native_action(task, command):
    if task not in (runtime.AIM, runtime.AIM2D):
        return command
    mouse = command.get("mouse", {})
    button = int(bool(command.get("mouse_click") or command.get("mouse_hold")))
    if task == runtime.AIM2D and command.get("mouse_hold"):
        button = 2
    return [mouse.get("dx", 0), mouse.get("dy", 0), button]


def craft_row(s):
    stacks = {}
    for prefix, items in (("inventory", s["inventory"]), ("craft", s["grid"])):
        for i, item in enumerate(items):
            if item:
                stacks[f"{prefix}_{i}"] = item
    if s["output"]:
        stacks["furnace_output" if s["mode"] == "furnace" else "craft_output"] = s[
            "output"
        ]
    for name in ("furnace_input", "furnace_fuel"):
        if s[name]:
            stacks[name] = s[name]
    for k, item in zip(("head", "chest", "legs", "feet", "offhand"), s["equipment"]):
        if item:
            stacks[f"equipment_{k}"] = item
    return {
        "mode": s["mode"],
        "invalid": s["invalid"],
        "completed": s["completed"],
        "book_open": s["book_open"],
        "round": s["round"],
        "stacks": stacks,
        "cursor_count": (s["cursor"] or {}).get("count", 0),
        "pointer": [math.floor(x * 1000 + 0.5) / 1000 for x in s["pointer"]],
        "request": s["request"].removeprefix("equip_").removeprefix("smelt_"),
    }


def project(task, s, seed):
    """Map runtime coordinates into the corresponding browser field conventions."""
    out = {
        "time": s["ticks"] * 1000 / 60,
        "score": s["score"],
        "reward": s["reward"],
        "terminated": s["terminated"] or s["truncated"],
        "seed": seed,
    }
    if task == runtime.AIM2D:
        out.update(
            hits=s["hits"],
            shots=s["shots"],
            cursor=[math.floor(x + 0.5) for x in s["cursor"]],
            target={
                "id": s["target_id"],
                "radius": s["radius"],
                "type": "target",
                "bay_id": f"target_bay_{s['bay']}",
                "x": math.floor(s["target"][0] + 0.5),
                "y": math.floor(s["target"][1] + 0.5),
                "vx": s["velocity"][0],
                "vy": s["velocity"][1],
            },
        )
    elif task == runtime.AIM:
        out.update(
            {key: s[key] for key in ("hits", "shots", "target", "view", "distance")}
        )
    elif task == runtime.CRAFT:
        out.update(craft_row(s))
    elif "/base_2d_" in task:
        out["player"] = dict(s["player"])
        if task == "player1/base_2d_arcade_planar":
            # game.js exports finiteInt(playerX/Y) via Math.trunc. Keep the
            # fractional simulation coordinates intact for all later steps.
            for axis in ("x", "y"):
                out["player"][axis] = math.trunc(s["player"][axis])
        kinds = (
            "enemy",
            "obstacle",
            "coin",
            "gap",
            "flag",
            "spike",
            "platform",
            "checkpoint",
        )
        out["entities"] = sorted(
            [e for e in s["entities"] if e["type"] in kinds and not e.get("collected")],
            key=lambda item: item["type"],
        )
    else:
        out["player"] = dict(
            s,
            camera_pitch=s.get("pitch"),
            charge_progress_ms=math.floor(s.get("charge", 0) * 1000 + 0.5),
        )
        if "checkpoint" in s:
            out["player"].update(yaw=s["angle"], z=0)
            a, b = s["checkpoint"]
            out["entities"] = [
                {
                    "id": f"checkpoint_{s['score']}",
                    "x": (a[0] + b[0]) / 2,
                    "y": (a[1] + b[1]) / 2,
                    "z": 0,
                }
            ]
        elif "coins" in s:
            out["player"]["y"] = 0
            out["entities"] = s["coins"]
        elif "goal" in s:
            out["entities"] = [{"id": "goal", "x": s["goal"][0], "z": s["goal"][1]}]
        elif "target" in s:
            out["entities"] = [
                {
                    "id": "target",
                    "x": s["target"][0],
                    "z": s["target"][1],
                    "heading": s["heading"],
                }
            ]
        else:
            out["entities"] = s["enemies"]
    return out


def compare(expected, actual, path, errors, issues):
    def record(before, after):
        issues.setdefault(path, {"field": path, "reference": before, "local": after})

    if isinstance(expected, dict) and isinstance(actual, dict):
        keys = set(expected)
        if path == "stacks":
            keys.update(actual)
        for k in sorted(keys):
            compare(
                expected.get(k, "<missing>"),
                actual.get(k, "<missing>"),
                path + "." + k if path else k,
                errors,
                issues,
            )
    elif isinstance(expected, list) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            record(len(expected), len(actual))
        for i, (a, b) in enumerate(zip(expected, actual)):
            compare(a, b, f"{path}[{i}]", errors, issues)
    elif type(expected) in (int, float) and type(actual) in (int, float):
        if not math.isfinite(actual) or not math.isfinite(expected):
            record(str(expected), str(actual))
            return
        delta = abs(actual - expected)
        if path.rsplit(".", 1)[-1] in ("angle", "yaw", "heading") or path in (
            "view[0]",
            "target[0]",
        ):
            delta = abs(math.remainder(actual - expected, math.tau))
        group = path.split(".", 1)[0].split("[", 1)[0]
        errors[group] = max(errors.get(group, 0), delta)
        if delta > (0 if path.rsplit(".", 1)[-1] in DISCRETE else TOLERANCE):
            record(expected, actual)
    elif expected != actual or type(expected) != type(actual):
        record(expected, actual)


def replay(task, ep):
    errors = {}
    first = None
    differences = Counter()
    episode = {"kind": ep["kind"], "seed": ep["seed"], "steps": 0, "errors": errors}
    i = 0
    try:
        if "error" in ep:
            raise RuntimeError("Chromium: " + ep["error"])
        s = runtime.reset(task, ep["seed"])
        rows = ep["rows"]
        if (
            not rows
            or len(rows) != len(ep["actions"]) + 1
            and not rows[-1]["terminated"]
        ):
            raise ValueError("incomplete trace")
        for i, row in enumerate(rows):
            if i:
                s = runtime.step(task, s, native_action(task, ep["actions"][i - 1]))
                episode["steps"] += 1
            issues = {}
            compare(row, project(task, s, ep["seed"]), "", errors, issues)
            for key in ("score", "reward"):
                if row[key] != s[key] and "first_score_or_reward_delta" not in episode:
                    episode["first_score_or_reward_delta"] = {
                        "seed": ep["seed"],
                        "step": i,
                        "field": key,
                        "reference": row[key],
                        "local": s[key],
                        "actions": ep["actions"][:i],
                    }
            if issues and first is None:
                first = {"step": i, **next(iter(issues.values()))}
            differences.update(k.split(".", 1)[0].split("[", 1)[0] for k in issues)
        episode["score"] = s["score"]
    except Exception as exc:  # noqa: BLE001 - keep all comparisons and record a reproducer
        differences["exception"] += 1
        first = first or {"step": i, "error": repr(exc)}
    if first is not None:
        first["actions"] = ep["actions"][: first["step"]]
        episode.update(first=first, differences=dict(differences))
    return episode


def load(task, folder):
    name = task.split("/")[1]
    path = folder / (name + ".json.gz")
    data = json.loads(gzip.decompress(path.read_bytes()))
    if data["game"] != name:
        raise ValueError("wrong reference game")
    return data["episodes"], sha(path)


def evaluate(task, folder=DEFAULT):
    episodes, signature = load(task, folder)
    if [e["seed"] for e in episodes] != SEEDS or [e["kind"] for e in episodes] != MODES:
        raise ValueError("unexpected seed or action inventory")
    runs = [replay(task, e) for e in episodes]
    errors = {}
    counts = Counter()
    failed = []
    for row in runs:
        for key, error in row["errors"].items():
            errors[key] = max(errors.get(key, 0), error)
        if "first" in row:
            failed.append(row)
            counts.update(row["differences"].keys())
    return {
        "reference_sha256": signature,
        "passed": len(runs) - len(failed),
        "total": len(runs),
        "steps": sum(r["steps"] for r in runs),
        "reference_terminals": sum(
            bool(ep["rows"] and ep["rows"][-1]["terminated"]) for ep in episodes
        ),
        "traces_with_reward": sum(
            any(row["reward"] != 0 for row in ep["rows"]) for ep in episodes
        ),
        "score_or_reward_deltas": [
            r["first_score_or_reward_delta"]
            for r in runs
            if "first_score_or_reward_delta" in r
        ],
        "max_errors": errors,
        "failed_resets": sum(r["first"]["step"] == 0 for r in failed),
        "failures": failed,
        "traces_with_field_mismatch": dict(counts),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("reports/player_matrix.json"))
    parser.add_argument("--task", choices=TASKS, action="append")
    args = parser.parse_args()
    results = {}
    for task in args.task or TASKS:
        try:
            row = evaluate(task, args.folder)
        except Exception as exc:  # noqa: BLE001 - surface missing, corrupt or failed IDs
            row = {"passed": 0, "total": 0, "steps": 0, "error": repr(exc)}
        results[task] = row
        print(
            task,
            row["passed"],
            row.get("error", row.get("traces_with_field_mismatch")),
            flush=True,
        )
    total = sum(row["total"] for row in results.values())
    passed = sum(row["passed"] for row in results.values())
    steps = sum(row["steps"] for row in results.values())
    report = {
        "passed": passed,
        "total": total,
        "steps": steps,
        "expected": 32 * len(results),
        "abs_tolerance": TOLERANCE,
        "modes": dict(Counter(MODES)),
        "tasks": results,
    }
    write(args.out, report)
    print(f"{passed}/{report['expected']} traces, {steps} decisions")
    raise SystemExit(int(passed != report["expected"]))


if __name__ == "__main__":
    main()
