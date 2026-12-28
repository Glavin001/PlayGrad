"""Compare optional typed CPU commands directly to original GymEnv rejections."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path


def worker_paths():
    # Use the browser interpreter's original package versions. Both local
    # CPython runtimes use the same ABI. Add the CPU wheels last for JAX.
    sys.path.append(
        f"/work/.venv/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )


async def compare():
    from player1.gym import GymEnv
    from playwright.async_api import Error

    from playgrad.files import sha
    from playgrad.player_gym import GymEpisode
    from reference.player_inputs import INVALID
    from scripts.player_inputs import ROOT, check, load

    results, traces, valid = [], {}, {}
    for key, root in (("main", ROOT), ("boundaries", ROOT / "boundaries")):
        saved = load(root)
        traces[key] = sha(root / "trace.json.gz")
        for case, trace in saved["traces"].items():
            if trace["mode"] != "relative":
                continue
            viewport = tuple(trace["requested"])
            game = trace["game"]
            env = GymEpisode("player1/" + game, viewport=viewport)
            for name in (case, case.replace("/relative/", "/absolute/")):
                sample = dict(saved["traces"][name])
                sample.pop("invalid", None)
                row = check(sample, saved["seed"], env)
                valid[key + "/" + name] = {
                    "accepted": len(row["ticks"]) - 1,
                    "expected": len(sample["actions"]),
                    "failures": row["failures"],
                }
            absolute = saved["traces"][name]
            if "invalid" not in absolute:
                continue
            env.reset(seed=saved["seed"])
            actions = absolute.get("invalid_actions", INVALID)
            async with GymEnv(game, width=viewport[0], height=viewport[1]) as gym:
                await gym.reset(seed=saved["seed"])
                browser = gym.page.context.browser.version
                if browser != saved["browser"]:
                    raise RuntimeError("Browser version drift")
                for idx, (command, expected) in enumerate(
                    zip(actions, absolute["invalid"], strict=True)
                ):
                    local_before = deepcopy((env.state, env.count))
                    browser_before = await gym.page.evaluate("gameAPI.getState()")
                    local = original = None
                    try:
                        env.step(deepcopy(command))
                    except (RuntimeError, ValueError, Error) as exc:
                        local = exc
                    try:
                        await gym.step(deepcopy(command))
                    except (RuntimeError, ValueError, Error) as exc:
                        original = exc
                    browser_after = await gym.page.evaluate("gameAPI.getState()")
                    # timestampMs is the browser's sampling time, independent
                    # of the paused simulation clock gameTimeMs. Keep the raw
                    # difference list and require all simulation keys to match.
                    changed = sorted(
                        k
                        for k in browser_before.keys() | browser_after.keys()
                        if k not in browser_before
                        or k not in browser_after
                        or browser_before[k] != browser_after[k]
                    )
                    results.append(
                        {
                            "trace": key + "/" + name,
                            "index": idx,
                            "expected": expected,
                            "local_class": type(local).__name__,
                            "original_class": type(original).__name__,
                            "same_type": original is not None and type(local) is type(original),
                            "binding": type(original).__module__,
                            "headline": str(original).splitlines()[0],
                            "local_message": str(local),
                            "same_headline": str(local) == str(original).splitlines()[0],
                            "local_unchanged": local_before == (env.state, env.count),
                            "original_unchanged": browser_before == browser_after,
                            "original_changed_keys": changed,
                            "game_unchanged": not (set(changed) - {"timestampMs"}),
                        }
                    )
            print("Checked", game, viewport, file=sys.stderr, flush=True)
    return {
        "mode": "playgrad.player_gym.GymEpisode",
        "browser": browser,
        "commit": saved["commit"],
        "playwright": version("playwright"),
        "trace_sha256": traces,
        "commands": sum(r["expected"] for r in valid.values()),
        "accepted": sum(r["accepted"] for r in valid.values()),
        "failed_rows": sum(len(r["failures"]) for r in valid.values()),
        "validation_differences": sum(
            not (r["local_unchanged"] and r["game_unchanged"]) for r in results
        ),
        "raw_snapshot_changes": sum(not r["original_unchanged"] for r in results),
        "invalid_commands": len(results),
        "exception_type_differences": sum(
            not r["same_type"] or r["expected"] != r["original_class"] for r in results
        ),
        "headline_differences": sum(not r["same_headline"] for r in results),
        "traces": valid,
        "comparisons": results,
    }


def run(out):
    from playgrad.files import write

    process = subprocess.run(
        [".venv-player/bin/python", __file__, "--worker"],
        env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Player-1"},
        stdout=subprocess.PIPE,
        text=True,
        timeout=180,
        check=True,
    )
    result = json.loads(process.stdout)
    write(out, result)
    print({k: v for k, v in result.items() if k not in ("comparisons", "traces")})
    if (
        result["commands"] != 393
        or result["accepted"] != 393
        or result["invalid_commands"] != 118
        or result["failed_rows"]
        or result["validation_differences"]
        or result["exception_type_differences"]
        or result["headline_differences"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker_paths()
        print(json.dumps(asyncio.run(compare()), allow_nan=False))
    else:
        run(args.out)
