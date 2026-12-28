"""Compare rejected CPU commands to live GymEnv calls across separate Python environments."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from copy import deepcopy

from playgrad.files import sha, write
from playgrad.player_errors import encode_error, gym_error


def rejected():
    from playgrad.player_episode import Episode
    from scripts.player_inputs import ROOT, load

    saved = load(ROOT/"boundaries")
    tests = []
    for case in saved["traces"].values():
        if "invalid_actions" not in case:
            continue
        env = Episode("player1/"+case["game"], viewport=tuple(case["requested"]), errors="standalone")
        env.reset(saved["seed"])
        for command, expected in zip(case["invalid_actions"], case["invalid"], strict=True):
            before = deepcopy(env.state)
            try:
                env.step(command)
            except (RuntimeError, ValueError) as exc:
                record = encode_error(exc)
            else:
                raise AssertionError("Local command was accepted")
            if env.state != before or env.count:
                raise AssertionError("Local rejection changed state")
            tests.append(dict(game=case["game"], command=command, stored_class=expected,
                              record=record, viewport=case["requested"], seed=saved["seed"]))
    return tests


async def compare(tests):
    from itertools import groupby
    from player1.gym import GymEnv
    from playwright.async_api import Error

    rows = []
    for game, group in groupby(tests, key=lambda r: r["game"]):
        cases = list(group)
        w, h = cases[0]["viewport"]
        async with GymEnv(game, width=w, height=h) as gym:
            await gym.reset(seed=cases[0]["seed"])
            browser = gym.page.context.browser.version
            for case in cases:
                try:
                    await gym.step(case["command"])
                except (RuntimeError, ValueError, Error) as exc:
                    original = exc
                else:
                    raise AssertionError("Original accepted the command")
                try:
                    raise gym_error(case["record"])
                except Error as exc:
                    adapted = exc
                rows.append(dict(**case, binding=type(original).__module__,
                                 original_class=type(original).__name__,
                                 original_headline=str(original).splitlines()[0],
                                 client_class=type(adapted).__name__,
                                 client_message=str(adapted),
                                 identical_type=type(original) is type(adapted) is Error,
                                 same_headline=str(original).splitlines()[0] == str(adapted)))
    return dict(browser=browser, comparisons=rows)


def run():
    from scripts.player_inputs import ROOT

    result = subprocess.run(
        [".venv-player/bin/python", __file__, "--reference"],
        env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Player-1"},
        input=json.dumps(rejected()), text=True, capture_output=True, timeout=90,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    report = json.loads(result.stdout)
    rows = report["comparisons"]
    if len(rows) != 6 or any(not r["identical_type"] or not r["same_headline"]
                             or r["original_class"] != r["stored_class"] for r in rows):
        raise AssertionError(rows)
    report.update(boundary_trace_sha256=sha(ROOT/"boundaries/trace.json.gz"),
                  core_differences=sum(r["record"]["kind"] != r["original_class"] for r in rows),
                  client_differences=sum(not r["identical_type"] for r in rows))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.reference:
        print(json.dumps(asyncio.run(compare(json.load(sys.stdin)))))
    else:
        write(args.out, run())
