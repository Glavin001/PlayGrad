"""Check a Player-1 PPO run against the pinned browser games.

Control is closed-loop on the local port, then open-loop in Chromium. The
browser receives commands, difficulty and seeds, never local scores or states.
"""

import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playgrad import player_epoch as training
from playgrad import player_policy
from playgrad.files import read, sha, write
from playgrad.player_episode import Episode
from reference.player_long import ROOT
from scripts.player_matrix import TOLERANCE, compare, project

UPDATES = {"wait": None, "initial": 0, "trained": 8}
WAIT = {"type": "game_step_action", "id": "wait", "duration_ms": 200}
FIELDS = ("reward", "score", "time", "terminated", "seed", "reason", "outcome")


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def load(run, selected=None):
    meta = read(run / "evaluation.json")
    tasks = meta["tasks"]
    if (
        read(run / "terminal.json")["status"] != "completed"
        or meta["method"] != "masked categorical PPO"
        or meta["updates"] != UPDATES["trained"]
        or meta["decision_limit"] != training.CAP
        or not tasks
        or len(set(tasks)) != len(tasks)
        or not set(tasks) <= set(player_policy.TASKS)
    ):
        raise ValueError("expected a completed Player-1 PPO run")
    if selected and selected not in tasks:
        raise ValueError("task was not included in this run")
    for name in (
        "ckpt/actor_000000.npz",
        "ckpt/actor_000008.npz",
        "policy_spec.json",
        "scores.json.gz",
    ):
        if sha(run / name) != meta["artifact_sha256"][name]:
            raise ValueError("changed artifact " + name)
    if read(run / "policy_spec.json")["training_tasks"] != tasks:
        raise ValueError("policy and report disagree")
    logs = unpack(run / "scores.json.gz")
    expected = [
        (task, mode, training.seed_for(task, i, False))
        for task in tasks
        for mode in UPDATES
        for i in range(training.PANEL)
    ]
    if [(r["task"], r["mode"], r["seed"]) for r in logs] != expected:
        raise ValueError("missing or reordered evaluation trials")
    player_policy._load.cache_clear()
    return meta, [r for r in logs if not selected or r["task"] == selected]


def case(log):
    return {
        "seed": log["seed"],
        "difficulty": training.difficulty(log["task"]),
        "mode": log["mode"],
        "actions": [a or WAIT for a, _ in log["actions_rewards"]],
    }


def capture(logs, folder):
    groups = {}
    for log in logs:
        groups.setdefault(log["task"].split("/")[1], []).append(case(log))
    with tempfile.TemporaryDirectory() as tmp:
        commands = Path(tmp) / "commands.json"
        write(commands, groups)
        subprocess.run(
            [
                ".venv-player/bin/python",
                "-m",
                "reference.player_epoch_browser",
                str(commands),
                str(folder),
            ],
            check=True,
            timeout=460,
            env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Player-1"},
        )


def check_row(task, state, seed, frame, step, row):
    local = project(task, dict(state, truncated=False), seed)
    local["reason"] = state.get("reason") if state["terminated"] else None
    local["outcome"] = "fail" if state["terminated"] else None
    issues = {}
    compare(frame, local, "", row["max_errors"], issues)
    if any(key not in frame for key in FIELDS):
        raise ValueError("incomplete native frame")
    for key, issue in issues.items():
        row.setdefault(
            "first_result" if key in FIELDS else "first_state", dict(step=step, **issue)
        )


def replay(run, log, summary, native):
    task, seed, mode = log["task"], log["seed"], log["mode"]
    request = case(log)
    wrong_difficulty = native["actual_difficulty"] not in (None, request["difficulty"])
    if wrong_difficulty or any(native[k] != v for k, v in request.items()):
        raise ValueError("browser used different commands, seed or difficulty")
    env = Episode(task, training.CAP)
    state = env.reset(seed, {"difficulty": request["difficulty"]})
    frames = native["frames"]
    actions = log["actions_rewards"]
    row = {"seed": seed, "mode": mode, "max_errors": {}}
    check_row(task, state, seed, frames[0], 0, row)
    branch = None
    for i, (command, reward) in enumerate(actions, 1):
        if i == len(actions) // 2 + 1:
            branch = Episode(task, training.CAP)
            branch.state = json.loads(json.dumps(state, allow_nan=False))
            branch.count = env.count
        update = UPDATES[mode]
        actual = (
            {} if update is None else player_policy.action(run, task, state, update)
        )
        if actual != command:
            raise ValueError(f"actor differs on {task} {seed} {mode} step {i}")
        state = env.step(actual)
        if abs(state["reward"] - reward) > TOLERANCE:
            raise ValueError("port reward changed since training")
        if branch is not None:
            restored = branch.step(command)
            if json.dumps(restored, sort_keys=True, allow_nan=False) != json.dumps(
                state, sort_keys=True, allow_nan=False
            ):
                raise ValueError("local JSON state restore changed trajectory")
        if i < len(frames):
            check_row(task, state, seed, frames[i], i, row)
    final = frames[-1]
    if (
        not (state["terminated"] ^ state["truncated"])
        or env.count != summary["steps"]
        or summary["seed"] != seed
        or any(
            summary[k] != state.get(k) for k in ("terminated", "truncated", "reason")
        )
        or abs(summary["return"] - state["score"]) > TOLERANCE
    ):
        raise ValueError("saved port summary changed")
    total = math.fsum(f["reward"] for f in frames[1:])
    events = [i for i, f in enumerate(frames) if abs(f["reward"]) > TOLERANCE]
    local_events = [i for i, (_, v) in enumerate(actions, 1) if abs(v) > TOLERANCE]
    done = [i for i, f in enumerate(frames) if f["terminated"]]
    expected_done = [env.count] if state["terminated"] else []
    port_ms = state["ticks"] * 1000 / 60
    row.update(
        original_steps=len(frames) - 1,
        port_steps=env.count,
        original_end_ms=final["time"],
        port_end_ms=port_ms,
        original_return=total,
        port_return=summary["return"],
        original_terminated=final["terminated"],
        original_reason=final["reason"],
        port_terminated=state["terminated"],
        port_truncated=state["truncated"],
        port_reason=state.get("reason"),
        reward_steps=events,
        port_reward_steps=local_events,
        restored_at=len(actions) // 2,
        return_gap=abs(total - summary["return"]),
        event_match=events == local_events,
        end_match=done == expected_done
        and len(frames) == env.count + 1
        and abs(port_ms - final["time"]) <= TOLERANCE
        and final["reason"] == (state.get("reason") if state["terminated"] else None),
    )
    row["matched"] = (
        "first_result" not in row
        and row["event_match"]
        and row["end_match"]
        and row["return_gap"] <= TOLERANCE
        and abs(final["score"] - total) <= TOLERANCE
    )
    return row


def paired(run, folder, meta, logs):
    games = {}
    for task in dict.fromkeys(r["task"] for r in logs):
        game = task.split("/")[1]
        path = folder / (game + ".json.gz")
        data = unpack(path)
        source = ROOT / game / "game.js"
        # Offline replay also works on a checkout with only the committed tapes.
        if data["game"] != game or (
            source.is_file() and data["game_js_sha256"] != sha(source)
        ):
            raise ValueError("browser game changed")
        expected = [r for r in logs if r["task"] == task]
        rows = []
        for i, (log, native) in enumerate(zip(expected, data["episodes"], strict=True)):
            ep = meta["evaluation"][task][log["mode"]]["episodes"][i % training.PANEL]
            rows.append(replay(run, log, ep, native))
        cold = data["repeat"] == next(
            e for e in data["episodes"] if e["mode"] == "trained"
        )
        returns = {}
        for mode in UPDATES:
            values = [row for row in rows if row["mode"] == mode]
            returns[mode] = {
                side: math.fsum(r[side + "_return"] for r in values) / len(values)
                for side in ("original", "port")
            }
        games[task] = {
            "browser": data["browser"],
            "game_js_sha256": data["game_js_sha256"],
            "size": data["size"],
            "capture_sha256": sha(path),
            "cold_replay_exact": cold,
            "returns": returns,
            "episodes": rows,
        }
    rows = [row for game in games.values() for row in game["episodes"]]
    result = {
        "protocol": "Closed-loop reloaded actor on port, same commands open-loop in upstream Player-1.",
        "games": games,
        "count": len(games),
        "episodes": len(rows),
        "original_steps": sum(r["original_steps"] for r in rows),
        "port_steps": sum(r["port_steps"] for r in rows),
        "native_terminations": sum(r["original_terminated"] for r in rows),
        "port_time_limits": sum(r["port_truncated"] for r in rows),
        "native_reward_events": sum(len(r["reward_steps"]) for r in rows),
        "max_return_gap": max(r["return_gap"] for r in rows),
        "max_end_gap_ms": max(
            abs(r["port_end_ms"] - r["original_end_ms"]) for r in rows
        ),
        "tolerance": TOLERANCE,
        "event_matches": sum(r["event_match"] for r in rows),
        "end_matches": sum(r["end_match"] for r in rows),
        "result_matches": sum(r["matched"] for r in rows),
        "state_matches": sum("first_state" not in r for r in rows),
        "actor_commands_reproduced": sum(
            r["port_steps"] for r in rows if r["mode"] != "wait"
        ),
        "json_suffixes_restored": len(rows),
        "cold_replays_exact": sum(g["cold_replay_exact"] for g in games.values()),
        "source_sha256": {
            p: sha(p)
            for p in (
                "reference/player_epoch.py",
                "reference/player_epoch_browser.py",
                "scripts/player_matrix.py",
                "reference/player_matrix.py",
                "locks/sources.txt",
            )
        },
        "training_sha256": sha(run / "evaluation.json"),
    }
    result["passed"] = result["episodes"] == result["result_matches"] == result[
        "state_matches"
    ] and result["cold_replays_exact"] == len(games)
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--task")
    p.add_argument(
        "--replay",
        action="store_true",
        help="check existing captures under OUT/original",
    )
    args = p.parse_args(argv)
    start = time.monotonic()
    meta, logs = load(args.run, args.task)
    folder = args.out / "original"
    if not args.replay:
        folder.mkdir(parents=True, exist_ok=True)
        capture(logs, folder)
    result = paired(args.run, folder, meta, logs)
    if not args.replay:
        write(args.out / "original.json", result)
    print(
        {k: v for k, v in result.items() if k not in ("games", "source_sha256")},
        round(time.monotonic() - start, 2),
        "s",
    )
    if not result["passed"]:
        sys.exit("Player-1 mismatches detected")


if __name__ == "__main__":
    main()
