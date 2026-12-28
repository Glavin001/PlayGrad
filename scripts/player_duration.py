"""Replay native mixed-duration traces through the public Episode adapter."""

import gzip
import json
import math
import sys
from pathlib import Path

from playgrad.files import sha, write
from playgrad.player_episode import Episode
from scripts.player_gradient_forward import forward_signatures
from scripts.player_matrix import compare, project

ROOT = Path("reports/player-duration")


def load(root=ROOT):
    return json.loads(gzip.decompress((root / "trace.json.gz").read_bytes()))


def check(game, trace, seed):
    task = "player1/" + game
    env = Episode(task)
    state = env.reset(seed)
    group_errors = {}
    failed = []
    timeline = []
    rows = trace["rows"]
    if len(rows) != len(trace["actions"]) + 1:
        raise ValueError("missing native state")
    for i, expected in enumerate(rows):
        if i:
            state = env.step(trace["actions"][i - 1])
        timeline.append(state["ticks"])
        actual = project(task, state, seed)
        if game == "base_2d_drive_lane_collect":
            # This one game's game.js rounds the exported clock to whole ms.
            actual["time"] = math.floor(actual["time"] + 0.5)
        issues = {}
        compare(expected, actual, "", group_errors, issues)
        if issues:
            failed.append({"step": i, "differences": list(issues.values())})
    return {"ticks": timeline, "max_errors": group_errors, "failures": failed}


def main(root):
    trace = load(root)
    games = {
        game: check(game, run, trace["seed"]) for game, run in trace["games"].items()
    }
    total = sum(len(r["ticks"]) - 1 for r in games.values())
    failures = sum(len(r["failures"]) for r in games.values())
    data = {k: v for k, v in trace.items() if k != "games"}
    data.update(
        games=games,
        steps=total,
        failed_rows=failures,
        trace_sha256=sha(root / "trace.json.gz"),
    )
    write(root / "comparison.json", data)
    write(root / "native-forward.json", forward_signatures())
    print(
        total, "steps across", len(games), "games.", failures, "rows with differences."
    )
    if failures:
        for game, run in games.items():
            if run["failures"]:
                print(game, str(run["failures"][0])[:450])
        raise SystemExit(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
