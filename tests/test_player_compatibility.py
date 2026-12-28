"""Offline evidence audit for the explicit typed GymEpisode API."""

import json
import subprocess

from playgrad.files import read, sha
from reference.player_inputs import INVALID
from scripts.player_inputs import ROOT, load


def test_full_compatibility_panel():
    report = read(ROOT / "compatibility.json")
    assert report["mode"] == "playgrad.player_gym.GymEpisode"
    assert report["commands"] == report["accepted"] == 393
    assert report["failed_rows"] == report["validation_differences"] == 0
    assert report["exception_type_differences"] == report["headline_differences"] == 0
    expected = {}
    valid = {}
    for group, root in (("main", ROOT), ("boundaries", ROOT / "boundaries")):
        saved = load(root)
        assert report["commit"] == saved["commit"]
        assert report["browser"] == saved["browser"]
        assert report["trace_sha256"][group] == sha(root / "trace.json.gz")
        for name, trace in saved["traces"].items():
            key = group + "/" + name
            n = len(trace["actions"])
            valid[key] = {"expected": n, "accepted": n, "failures": []}
            if "invalid" in trace:
                actions = trace.get("invalid_actions", INVALID)
                for i, (action, kind) in enumerate(zip(actions, trace["invalid"], strict=True)):
                    expected[(key, i)] = {
                        "action": action,
                        "kind": kind,
                        "game": trace["game"],
                        "viewport": trace["requested"],
                        "seed": saved["seed"],
                    }
    assert report["traces"] == valid
    assert len({r["game"] for r in expected.values()}) == 16
    assert len(expected) == len(report["comparisons"]) == report["invalid_commands"] == 118
    replay = []
    for row in report["comparisons"]:
        case = expected.pop((row["trace"], row["index"]))
        assert row["expected"] == row["local_class"] == row["original_class"] == case["kind"]
        assert row["same_type"] and row["same_headline"] and row["headline"] == row["local_message"]
        assert row["local_unchanged"] and row["game_unchanged"]
        assert row["original_changed_keys"] in ([], ["timestampMs"])
        assert row["original_unchanged"] == (not row["original_changed_keys"])
        replay.append(dict(**case, headline=row["headline"]))
    assert not expected
    assert report["raw_snapshot_changes"] == sum(
        not row["original_unchanged"] for row in report["comparisons"]
    )
    subprocess.run(
        [
            ".venv-player/bin/python",
            "-c",
            """
import sys, json
from scripts.player_compatibility import worker_paths
worker_paths()
from playgrad.player_gym import GymEpisode
from playwright.async_api import Error
from copy import deepcopy

uninitialized = GymEpisode("player1/base_2d_aim")
try:
    uninitialized.step({"type":"wrong"})
except RuntimeError as exc:
    assert str(exc) == "Reset the environment before stepping"
else:
    raise AssertionError("Lifecycle must precede command validation")

envs = {}
for case in json.load(sys.stdin):
    game=case["game"]
    key=(game,tuple(case["viewport"]))
    if key not in envs:
        envs[key]=GymEpisode("player1/"+game, viewport=key[1])
        envs[key].reset(seed=case["seed"])
    env=envs[key]
    before=deepcopy((env.state,env.count))
    try:
        env.step(case["action"])
    except (RuntimeError, ValueError, Error) as exc:
        assert type(exc) is {"Error":Error,"RuntimeError":RuntimeError,"ValueError":ValueError}[case["kind"]]
        assert str(exc)==case["headline"]
    else:
        raise AssertionError("Unexpected acceptance")
    assert (env.state,env.count)==before

try:
    env.step({"id":"wait","duration_ms":1})
except ValueError:
    pass
else:
    raise AssertionError("Untyped commands are not GymEnv commands")
assert env.step({"type":"game_step_action","id":"wait","duration_ms":1})["ticks"] == 1
assert env.count == 1
""",
        ],
        input=json.dumps(replay),
        text=True,
        check=True,
        timeout=45,
    )


def test_standalone_stays_browser_independent():
    subprocess.run(
        [
            ".venv/bin/python",
            "-c",
            """
import sys
from playgrad.player_episode import Episode
from playgrad.player_gym import GymEpisode
env = Episode("player1/base_2d_arcade_planar", errors="standalone")
env.reset()
env.step({"keys":["w"]})
try:
    env.step({"type":"game_step_action","id":"control","duration_ms":1,
              "mouse":{"mode":"relative","dx":1001}})
except RuntimeError as exc:
    assert exc.player1_code == "relative_pointer_range"
else:
    raise AssertionError("Invalid relative pointer movement")
assert env.count == 1
assert "playwright" not in sys.modules
""",
        ],
        check=True,
        timeout=15,
    )
