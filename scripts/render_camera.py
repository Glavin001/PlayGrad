"""Paired native movement visibility probes. The same actions drive both games."""

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

from playgrad.files import read, sha, write
from playgrad.pixels import ROOT, config

GAME = "base_3d_movement"
SEEDS = (42, 7, 17, 23, 37, 57, 101, 263)
EXTRA = tuple(range(300, 308))


def control(dx, dy, keys=()):
    return {
        "type": "game_step_action",
        "id": "control",
        "duration_ms": 200,
        "mouse": {"mode": "relative", "dx": dx, "dy": dy},
        "key_hold": list(keys),
    }


ACTIONS = (
    control(-220, 80, ["w"]),
    control(440, -160, ["d"]),
    control(830, 80),
    control(-1000, 0),
)


async def original(out, seeds):
    from player1.gym import GymEnv

    records = {}
    async with GymEnv(GAME) as gym:
        for seed in seeds:
            frame = await gym.reset(seed=seed)
            for i, action in enumerate([None, *ACTIONS]):
                if action:
                    frame = await gym.step(action)
                key = f"{seed}-{i}"
                frame.image.save(out / f"{key}-native.png")
                raw = await gym.page.evaluate("gameAPI.getState()")
                player = raw["game_state"]["player"]
                env = raw["game_state"]["environment"]
                records[key] = {
                    "x": player["x"],
                    "z": player["z"],
                    "yaw": player["yaw"],
                    "pitch": player["pitch"],
                    "goal": [env["goal"]["x"], env["goal"]["z"]],
                    "fov": env["camera_fov"],
                    "time_ms": raw["gameTimeMs"],
                }
        write(
            out / "original.json",
            {"records": records, "browser": gym.page.context.browser.version},
        )


def render(out):
    from playwright.sync_api import sync_playwright

    seeds, states = json.load(sys.stdin)
    asyncio.run(original(out, seeds))
    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--disable-gpu", "--disable-background-networking"]
        )
        page = browser.new_page(offline=True, service_workers="block")
        cfg = config("player1/" + GAME)
        page.set_content(
            f'<canvas data-public="true" width="{cfg["width"]}" height="{cfg["height"]}"></canvas>'
        )
        page.add_script_tag(content=(ROOT / "threed/renderer.js").read_text())
        for id, state in states.items():
            url = page.evaluate(
                """s=>{
                const canvas=document.querySelector('canvas');
                render3D(canvas,s,s.game);
                return canvas.toDataURL()
            }""",
                state,
            )
            (out / f"{id}-viewer.png").write_bytes(base64.b64decode(url.split(",")[1]))
            # Use the public policy transform on the port. The original Gym
            # screenshot supplies the independent decoded PNG reference.
            native_url = (
                "data:image/png;base64,"
                + base64.b64encode((out / f"{id}-native.png").read_bytes()).decode()
            )
            for small, source in (("rl", native_url), ("training", None)):
                result = page.evaluate(
                    """async url=>{
                    let img=document.querySelector("canvas");
                    if(url){img=new Image();img.src=url;await img.decode()}
                    const dest=document.createElement('canvas');dest.width=dest.height=96;
                    const ctx=dest.getContext('2d',{willReadFrequently:true});
                    ctx.imageSmoothingQuality='high';
                    if(url)ctx.drawImage(img,0,0,96,96);
                    else await drawMovementObservation(ctx,img);
                    return dest.toDataURL()
                }""",
                    source,
                )
                (out / f"{id}-{small}.png").write_bytes(
                    base64.b64decode(result.split(",")[1])
                )
        browser.close()


def compare(out, dest, seeds=SEEDS):
    import numpy as np
    from PIL import Image, ImageDraw

    from playgrad import threed
    from scripts.render_metrics import arr, flag, foreground, pair, score_pairs, stats

    def cloth_mask(image):
        return foreground(image, (122, 203, 185), 32 if image.shape[1] == 96 else 16)

    def cloth(image):
        h, w = image.shape[:2]
        y, x = np.nonzero(cloth_mask(image))
        return stats((x + 0.5) / w, (y + 0.5) / h)

    def outside(full, compact):
        """Count compact hits without a full-size hit in their pixel footprint."""
        h, w = full.shape[:2]
        original = cloth_mask(full)
        misses = 0
        for y, x in zip(*np.nonzero(cloth_mask(compact)), strict=True):
            patch = original[
                y * h // 96 : ((y + 1) * h + 95) // 96,
                x * w // 96 : ((x + 1) * w + 95) // 96,
            ]
            if not patch.any():
                misses += 1
        return misses

    states = {}
    for seed in seeds:
        s = threed.reset(GAME, seed)
        states[f"{seed}-0"] = s
        for i, action in enumerate(ACTIONS, 1):
            s = threed.step(GAME, s, action)
            states[f"{seed}-{i}"] = s
    subprocess.run(
        [
            ".venv-player/bin/python",
            __file__,
            "--worker",
            out,
        ],
        env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Player-1"},
        input=json.dumps([seeds, states]),
        text=True,
        check=True,
        timeout=90,
    )
    data = read(out / "original.json")
    data.update(
        seeds=seeds,
        actions=ACTIONS,
        revision=dict(
            line.split() for line in Path("locks/sources.txt").read_text().splitlines()
        )["TencentARC/Player-1"],
        renderer=sha(ROOT / "threed/renderer.js"),
        rgb={},
        cloth_outside_full_mask={},
        mismatches={},
    )
    for key, state in states.items():
        current = {
            **state,
            "time_ms": state["ticks"] * 1000 / 60,
            "fov": 70 + state.get("fov_offset", 0),
        }
        errors = [
            field
            for field, value in data["records"][key].items()
            if not np.allclose(current[field], value, atol=1e-8, rtol=0)
        ]
        if errors:
            data["mismatches"][key] = errors
        images = {
            kind: arr(out / f"{key}-{kind}.png")
            for kind in ("native", "viewer", "rl", "training")
        }
        data["rgb"][key] = {
            k: sha256(v.tobytes()).hexdigest() for k, v in images.items()
        }
        data["cloth_outside_full_mask"][key] = {
            "original": outside(images["native"], images["rl"]),
            "port": outside(images["viewer"], images["training"]),
        }
    print("Camera and clock mismatches", data["mismatches"])
    for key, left, right, detect in (
        ("full", "native", "viewer", flag),
        ("low", "rl", "training", flag),
        ("full_cloth", "native", "viewer", cloth),
        ("low_cloth", "rl", "training", cloth),
    ):
        rows = []
        for id in states:
            one, two = [detect(arr(out / f"{id}-{k}.png")) for k in (left, right)]
            rows.append(pair(one, two, 822, 463, case=id))
        metrics = score_pairs(rows)
        metrics["disagreements"] = [
            row["case"]
            for row in rows
            if (row["original"]["pixels"] >= 4) != (row["port"]["pixels"] >= 4)
        ]
        data[key] = {"rows": rows, "summary": metrics}
        print(key, metrics)
    name = "camera-extra" if seeds == EXTRA else "camera"
    write(dest / f"{name}-probes.json", data)
    sheet = Image.new("RGB", (1650, 46 + len(seeds) * 100), "#15243b")
    pen = ImageDraw.Draw(sheet)
    for i, title in enumerate(
        [
            "Reset",
            "Forward + look left",
            "Strafe + look right",
            "Turn away",
            "Look back",
        ]
    ):
        pen.text((56 + 320 * i, 16), title + "  /  native  ·  port", fill="white")
    for i, seed in enumerate(seeds):
        pen.text((8, 83 + i * 100), str(seed), fill="#bedafa")
        for j in range(1 + len(ACTIONS)):
            for k, kind in enumerate(("native", "viewer")):
                with Image.open(out / f"{seed}-{j}-{kind}.png") as img:
                    sheet.paste(
                        img.resize((156, 88), Image.Resampling.LANCZOS),
                        (56 + 320 * j + 158 * k, 46 + i * 100),
                    )
    sheet.save(dest / f"{name}-pairs.png")


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        render(Path(sys.argv[2]))
    else:
        for seeds in (SEEDS, EXTRA):
            with tempfile.TemporaryDirectory() as directory:
                compare(Path(directory), Path(sys.argv[1]), seeds)
