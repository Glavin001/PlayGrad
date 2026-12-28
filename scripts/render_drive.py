"""Player-1 country driving camera. Same native controls and no simulator overlays."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from playgrad.files import read, sha, write
from reference.player_inputs import cmd
from scripts.render_duel import render, summary

GAME = "base_3d_drive"
TASK = "player1/" + GAME
SEEDS = (42, 7, 17, 23, 37, 57, 101, 263)
ACTIONS = tuple(cmd(key_hold=list(keys)) for keys in ("w", "w", "w", "w", "w", "wa", "wd"))


async def capture(folder):
    from player1.gym import GymEnv

    records = {}
    async with GymEnv(GAME) as gym:
        for seed in SEEDS:
            for i, action in enumerate((None, *ACTIONS)):
                frame = await gym.step(action) if action else await gym.reset(seed=seed)
                key = f"{seed}-{i}"
                frame.image.save(folder / f"{key}-native.png")
                raw = await gym.page.evaluate("gameAPI.getState()")
                p = raw["game_state"]["player"]
                records[key] = {
                    "x": p["x"],
                    "y": p["y"],
                    "angle": p["angle"],
                    "checkpoint": raw["metrics"]["route_checkpoint_index"],
                }
            print("Original", seed, flush=True)
        write(folder / "original.json", {"browser": gym.page.context.browser.version, "records": records})


def replay():
    from playgrad.player_episode import Episode

    env = Episode(TASK)
    states = {}
    for seed in SEEDS:
        states[f"{seed}-0"] = env.reset(seed)
        for i, action in enumerate(ACTIONS, 1):
            states[f"{seed}-{i}"] = env.step(action)
    return states


def compare(folder, states, dest):
    from PIL import Image, ImageDraw

    from scripts.render_metrics import (
        arr,
        car_paint,
        gate_stripe,
        pair,
        transverse_paint,
    )

    data = read(folder / "original.json")
    data.update(
        revision=dict(line.split() for line in Path("locks/sources.txt").read_text().splitlines())[
            "TencentARC/Player-1"
        ],
        task=TASK,
        seeds=SEEDS,
        actions=ACTIONS,
        renderer=sha("playgrad/threed/renderer.js"),
        mismatches={},
        rgb={},
        landmarks={},
    )
    for case, state in states.items():
        source = data["records"][case]
        observed = {**state, "checkpoint": state["score"]}
        errors = {k: observed[k] - v for k, v in source.items() if abs(observed[k] - v) > 1e-8}
        if errors:
            data["mismatches"][case] = errors
        images = {k: arr(folder / f"{case}-{k}.png") for k in ("native", "viewer", "rl", "training")}
        data["rgb"][case] = {k: sha256(img.tobytes()).hexdigest() for k, img in images.items()}
        for size, left, right in [("full", "native", "viewer"), ("low", "rl", "training")]:
            for detector in [car_paint, gate_stripe, transverse_paint]:
                group = data["landmarks"].setdefault(size + "_" + detector.__name__, {"rows": []})
                group["rows"].append(
                    pair(detector(images[left]), detector(images[right]), 822, 463, case=case)
                )
    for label, group in data["landmarks"].items():
        group["all"] = summary(group["rows"])
        print(label, group["all"])
    print("State mismatches", data["mismatches"])
    write(dest / "drive-probes.json", data)
    sheet = Image.new("RGB", (1520, 72 + len(SEEDS) * 105), "#15243b")
    pen = ImageDraw.Draw(sheet)
    pen.text((16, 10), "Country drive    /    original on the left, PlayGrad on the right", fill="white")
    for col, i in enumerate((0, 3, 5, 7)):
        x = 48 + col * 368
        pen.text((x, 36), f"Decision {i}   ·   {200 * i} ms", fill="#b2cfef")
        for row, seed in enumerate(SEEDS):
            y = 62 + row * 105
            if not col:
                pen.text((8, y + 40), str(seed), fill="#b2cfef")
            for k, name in enumerate(("native", "viewer")):
                with Image.open(folder / f"{seed}-{i}-{name}.png") as frame:
                    sheet.paste(frame.resize((178, 100), Image.Resampling.LANCZOS), (x + 180 * k, y))
    sheet.save(dest / "drive-pairs.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--measure-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        asyncio.run(capture(args.folder))
        render(args.folder, json.load(sys.stdin), TASK)
    else:
        states = replay()
        if not args.measure_only:
            args.folder.mkdir(parents=True, exist_ok=False)
            subprocess.run(
                [".venv-player/bin/python", __file__, str(args.folder), "--worker"],
                env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Player-1"},
                input=json.dumps(states),
                text=True,
                check=True,
                timeout=180,
            )
        compare(args.folder, states, args.dest or args.folder)
