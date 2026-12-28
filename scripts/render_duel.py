"""Compare spear charge and opponent visibility across native and policy frames."""

import argparse
import asyncio
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from playgrad.files import read, sha, write
from reference.player_inputs import LEFT, cmd, relative

GAME = "base_3d_duel"
TASK = "player1/" + GAME
DEV = (42, 7, 23)
CHECK = (37, 57, 2078)
ACTIONS = (
    cmd(mouse_hold=LEFT),
    cmd(mouse_hold=LEFT),
    cmd("wait", 50),
    cmd("wait", 100),
    cmd("wait", 200),
    cmd(mouse=relative(700, 0)),
    cmd(mouse=relative(-700, 0)),
)


async def capture(folder, seeds):
    from player1.gym import GymEnv

    records = {}
    async with GymEnv(GAME) as gym:
        for seed in seeds:
            frame = await gym.reset(seed=seed)
            for i, action in enumerate([None, *ACTIONS]):
                if action:
                    frame = await gym.step(action)
                key = f"{seed}-{i}"
                frame.image.save(folder / f"{key}-native.png")
                raw = await gym.page.evaluate("gameAPI.getState()")
                player = raw["game_state"]["player"]
                records[key] = dict(
                    time=raw["gameTimeMs"],
                    charge=player["charge_state"],
                    ms=player["charge_progress_ms"],
                    yaw=player["yaw"],
                    pitch=player["camera_pitch"],
                )
            print("Original", seed, flush=True)
            write(
                folder / "original.json",
                dict(browser=gym.page.context.browser.version, records=records),
            )


def render(folder, states, task=TASK):
    from PIL import Image
    from playwright.sync_api import sync_playwright
    from playgrad.pixels import JS, ROOT, config

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu", "--disable-background-networking"])
        page = browser.new_page(offline=True, service_workers="block")
        page.set_content('<canvas data-public="true"></canvas>')
        source = (
            (ROOT / "viewer.html")
            .read_text()
            .split("<script>", 1)[1]
            .split("function draw(){", 1)[0]
        )
        page.add_script_tag(content=source)
        page.add_script_tag(content=(ROOT / "threed/renderer.js").read_text())
        for key, state in states.items():
            data = page.evaluate(JS, dict(states=[state], config=config(task), book=False))[0]
            Image.frombytes("RGB", (96, 96), base64.b64decode(data)).save(
                folder / f"{key}-training.png"
            )
            raw = page.evaluate("canvas.toDataURL()")
            (folder / f"{key}-viewer.png").write_bytes(base64.b64decode(raw.split(",")[1]))
            original = base64.b64encode((folder / f"{key}-native.png").read_bytes()).decode()
            small = page.evaluate(
                """async url=>{
                const image=new Image(); image.src=url; await image.decode();
                const c=document.createElement("canvas"); c.width=c.height=96;
                const ctx=c.getContext("2d"); ctx.imageSmoothingQuality="high";
                ctx.drawImage(image,0,0,96,96); return c.toDataURL();
            }""",
                "data:image/png;base64," + original,
            )
            (folder / f"{key}-rl.png").write_bytes(base64.b64decode(small.split(",")[1]))
        browser.close()


def replay(seeds):
    from playgrad.player_episode import Episode

    env = Episode(TASK)
    states = {}
    for seed in seeds:
        states[f"{seed}-0"] = env.reset(seed)
        for i, act in enumerate(ACTIONS, 1):
            states[f"{seed}-{i}"] = env.step(act)
    return states


def run(folder, seeds, cached=False):
    states = replay(seeds)
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [".venv-player/bin/python", __file__, str(folder), "--worker"],
        env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Player-1"},
        input=json.dumps(dict(states=states, seeds=seeds, cached=cached)),
        text=True,
        check=True,
        timeout=180,
    )
    return states


def clock(state):
    label = state["attack_state"]
    if label == "idle":
        label = (
            "charged"
            if state["charge"] >= 0.4 - 1e-6
            else "charging"
            if state["charge"]
            else "ready"
        )
    return dict(
        time=state["ticks"] * 1000 / 60,
        charge=label,
        ms=1000 * state["charge"],
        yaw=state["yaw"],
        pitch=state["pitch"],
    )


def checks(original, state):
    local = clock(state)
    return [
        k
        for k, v in original.items()
        if (v != local[k] if k == "charge" else abs(v - local[k]) > 1e-6)
    ]


def sleeves(rgb, connected=False):
    """Dark teal first-person sleeves below the charge HUD."""
    import numpy as np
    from scripts.render_metrics import stats

    h, w, _ = rgb.shape
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    cloth = (g - r >= 12) & (b - r >= 16) & (b >= g) & (b - g <= 19) & (g < 80)
    cloth[: round(h * 0.68)] = False
    if connected:
        # Gallery footings share the sleeve color. The sleeves extend off
        # the lower edge. Allow the white row under the painted scene.
        from scipy.ndimage import label

        labels, _ = label(cloth)
        cloth &= np.isin(labels, labels[-2:])
    y, x = np.nonzero(cloth)
    return stats((x + 0.5) / w, (y + 0.5) / h)


def cuff(rgb):
    return sleeves(rgb, connected=True)


def charge_bar(rgb):
    """Read the two halves of the charge HUD without consulting state."""
    import numpy as np

    h, w, _ = rgb.shape
    # One sample per half of the progress bar, avoiding 25% tick marks.
    x = np.array([0.175, 0.825])
    r, g, b = rgb[int(h * 353 / 540), np.int32((373 + 214 * x) * w / 960)].astype(np.int16).T
    mint = (g > 110) & (g - r > 18) & (g > b)
    amber = (r > 140) & (g > 110) & (r - b > 40)
    dark = (r < 80) & (g < 80) & (b < 80)
    if amber.all():
        return 100
    if mint[0] and dark[1]:
        return 50
    return 0 if dark.all() else None


def summary(rows):
    from scripts.render_metrics import score_pairs

    return dict(
        **score_pairs(rows),
        disagreements=[
            r["case"] for r in rows if (r["original"]["pixels"] >= 4) != (r["port"]["pixels"] >= 4)
        ],
        exceptions=[r["case"] for r in rows if r["error"] is not None and r["error"] > 0.01],
    )


def compare(folder, states, dest, renderer=Path("playgrad/threed/renderer.js")):
    from scripts.render_metrics import arr, helmet, pair

    data = read(folder / "original.json")
    revision = dict(line.split() for line in Path("locks/sources.txt").read_text().splitlines())[
        "TencentARC/Player-1"
    ]
    seeds = list(dict.fromkeys(s["seed"] for s in states.values()))
    data.update(
        revision=revision,
        task=TASK,
        seeds=seeds,
        development=DEV,
        actions=ACTIONS,
        renderer=sha(renderer),
        mismatches={},
        rgb={},
        bar={},
        landmarks={},
    )
    for case, state in states.items():
        source = data["records"][case]
        errors = checks(source, state)
        if errors:
            data["mismatches"][case] = errors
        images = {
            k: arr(folder / f"{case}-{k}.png") for k in ("native", "viewer", "rl", "training")
        }
        data["rgb"][case] = {k: sha256(img.tobytes()).hexdigest() for k, img in images.items()}
        data["bar"][case] = {k: charge_bar(img) for k, img in images.items()}
        for size, left, right in [("full", "native", "viewer"), ("low", "rl", "training")]:
            for detector in [helmet, sleeves, cuff]:
                group = data["landmarks"].setdefault(size + "_" + detector.__name__, dict(rows=[]))
                group["rows"].append(
                    pair(detector(images[left]), detector(images[right]), 822, 463, case=case)
                )
    for key, values in data["landmarks"].items():
        for subset, selected in [("all", seeds), ("development", DEV), ("check", CHECK)]:
            rows = [r for r in values["rows"] if states[r["case"]]["seed"] in selected]
            values[subset] = summary(rows)
        print(key, values["all"], flush=True)
    data["bar_errors"] = [
        k
        for k, b in data["bar"].items()
        if any(v != data["records"][k]["ms"] / 4 for v in b.values())
    ]
    print("State", data["mismatches"], "HUD", data["bar_errors"])
    write(dest / "duel-probes.json", data)
    sheet(folder, dest, seeds)


def sheet(folder, dest, seeds):
    from PIL import Image, ImageDraw

    labels = [
        "Reset",
        "Hold 200 ms",
        "Hold 400 ms",
        "Release +50 ms",
        "Recover",
        "Recover +200 ms",
        "Turn",
        "Return",
    ]
    canvas = Image.new("RGB", (1800, 40 + len(seeds) * 162), "#16243a")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(labels):
        x = 56 + 218 * col
        draw.text((x, 6), label, fill="white")
        draw.text((x, 21), "Gym                             Port", fill="#a1cad3")
        for row, seed in enumerate(seeds):
            y = 40 + 162 * row
            if not col:
                draw.text((10, y + 14), str(seed), fill="white")
            for i, k in enumerate(("native", "viewer", "rl", "training")):
                image = Image.open(folder / f"{seed}-{col}-{k}.png")
                if i < 2:
                    image = image.resize((106, 60), Image.Resampling.LANCZOS)
                canvas.paste(image, (x + (i % 2) * 107 + 5 * (i // 2), y + 61 * (i // 2)))
    canvas.save(dest / "duel-pairs.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--dest", type=Path)
    args = parser.parse_args()
    if args.worker:
        job = json.load(sys.stdin)
        if not job["cached"]:
            asyncio.run(capture(args.folder, job["seeds"]))
        render(args.folder, job["states"])
    else:
        states = run(args.folder, DEV if args.dev else DEV + CHECK, args.cached)
        compare(args.folder, states, args.dest or args.folder)
