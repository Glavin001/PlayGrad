"""Replay default Player-1 episodes against the archived real GymEnv results.

The SDK supplies the public exception class only. No browser is started.
"""

import argparse
import json
import platform
import sys
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

from playwright.async_api import Error

from playgrad.files import read, sha, write
from playgrad.player_episode import Episode
from playgrad.player_errors import encode_error, gym_error
from reference.player_inputs import INVALID
from scripts.player_inputs import ROOT, check, load

BINDINGS = {(t.__module__, t.__name__): t for t in (ValueError, RuntimeError, Error)}


def rejection(env, action, original):
    before = deepcopy((env.state, env.count))
    binding = original["binding"], original["original_class"]
    expected = BINDINGS[binding]
    actual = None
    try:
        env.step(deepcopy(action))
    except (ValueError, RuntimeError, Error) as exc:
        actual = exc
    record = encode_error(actual) if actual is not None else None
    decoded = gym_error(json.loads(json.dumps(record))) if record else None
    return {
        "trace": original["trace"],
        "index": original["index"],
        "binding": binding[0],
        "original_class": binding[1],
        "local_binding": type(actual).__module__,
        "local_class": type(actual).__name__,
        "headline": original["headline"],
        "local_message": str(actual),
        "same_type": type(actual) is expected,
        "same_headline": str(actual) == original["headline"],
        "local_unchanged": (env.state, env.count) == before,
        "game_unchanged": original["game_unchanged"],
        "record": record,
        "roundtrip": type(decoded) is expected
        and str(decoded) == original["headline"]
        and encode_error(decoded) == record,
    }


def compare(reference=ROOT / "compatibility.json"):
    source = read(reference)
    originals = {(row["trace"], row["index"]): row for row in source["comparisons"]}
    if len(originals) != len(source["comparisons"]):
        raise ValueError("Duplicate original observation")
    if version("playwright") != source["playwright"]:
        raise ValueError("Player-1 SDK version changed")
    rows, valid = [], {}
    for panel, path in (("main", ROOT), ("boundaries", ROOT / "boundaries")):
        trace = load(path)
        if (
            sha(path / "trace.json.gz") != source["trace_sha256"][panel]
            or trace["browser"] != source["browser"]
            or trace["commit"] != source["commit"]
        ):
            raise ValueError("Original observations and input traces are unpaired")
        for key, start in trace["traces"].items():
            if start["mode"] != "relative":
                continue
            env = Episode("player1/" + start["game"], viewport=tuple(start["requested"]))
            for name in (key, key.replace("/relative/", "/absolute/")):
                sample = dict(trace["traces"][name])
                invalid = sample.pop("invalid", [])
                checked = check(sample, trace["seed"], env)
                label = panel + "/" + name
                valid[label] = {
                    "expected": len(sample["actions"]),
                    "accepted": len(checked["ticks"]) - 1,
                    "failures": checked["failures"],
                }
                if not invalid:
                    continue
                env.reset(trace["seed"])
                actions = sample.get("invalid_actions", INVALID)
                for index, (action, kind) in enumerate(zip(actions, invalid, strict=True)):
                    original = originals.pop((label, index))
                    if original["original_class"] != kind:
                        raise ValueError("Original exception type changed")
                    rows.append(rejection(env, action, original))
    if originals or set(valid) != set(source["traces"]):
        raise ValueError("Incomplete trace replay")
    return {
        "mode": "playgrad.player_episode.Episode",
        "errors": "auto",
        "reference": "archived GymEnv",
        "original_observations_sha256": sha(reference),
        "trace_sha256": source["trace_sha256"],
        "core_lock_sha256": sha(f"locks/core-linux-{platform.machine()}.txt"),
        "browser": source["browser"],
        "commit": source["commit"],
        "playwright": version("playwright"),
        "traces": valid,
        "comparisons": rows,
        "commands": sum(v["expected"] for v in valid.values()),
        "accepted": sum(v["accepted"] for v in valid.values()),
        "failed_rows": sum(len(v["failures"]) for v in valid.values()),
        "invalid_commands": len(rows),
        "validation_differences": sum(
            not r["game_unchanged"] or not r["local_unchanged"] or r["record"] is None
            for r in rows
        ),
        "exception_type_differences": sum(not r["same_type"] for r in rows),
        "headline_differences": sum(not r["same_headline"] for r in rows),
        "roundtrip_differences": sum(not r["roundtrip"] for r in rows),
    }


def forbid_browser(event, args):
    if event in {"subprocess.Popen", "os.posix_spawn", "os.system"}:
        raise RuntimeError("The CPU input audit cannot launch external processes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(forbid_browser)
    result = compare()
    write(args.out, result)
    print({k: v for k, v in result.items() if k not in ("traces", "comparisons")})
    if (
        result["accepted"] != result["commands"]
        or result["commands"] != 393
        or result["invalid_commands"] != 118
        or result["failed_rows"]
        or any(v for k, v in result.items() if k.endswith("_differences"))
    ):
        raise SystemExit(1)
