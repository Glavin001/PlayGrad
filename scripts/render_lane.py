"""Compare Player-1 Lane Drive coin and paint visibility with the public renderer."""

import argparse
import asyncio
import base64
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from playgrad.files import read, sha, write
from reference.player_inputs import cmd
from scripts.render_melee import OBSERVE, RENDERER

GAME = "base_3d_drive_lane"
TASK = "player1/" + GAME
SEEDS = (42, 7, 23, 37)
ACTIONS = (
    *(cmd("wait", 50) for _ in range(8)),
    *(cmd(ms=50, key_hold=["d"]) for _ in range(4)),
    *(cmd("wait", 100) for _ in range(3)),
    *(cmd(ms=100, key_hold=["a"]) for _ in range(4)),
    cmd("wait", 200),
)
ROLES = ("coin", "paint")
VARIANTS = ("native", "before", "viewer")
# Locate the oldest surviving coin by position. Its floor ring is a
# separate mesh and stays visible when checking the spinning solid.
MASK = """({x,z,hide})=>{
 const {renderer,scene,camera}=lastView;
 const groups=[];
 scene.traverse(g=>{
  if(g.isGroup && g.children[0]?.geometry?.type==="CylinderGeometry" &&
      Math.hypot(g.position.x+x,g.position.z-z)<1e-6)groups.push(g);
 });
 const paint=scene.getObjectByName("coast-lanes");
 if(groups.length!==1 || !paint)throw Error("Coin or paint not found");
 const coin=groups[0];
 coin.visible=hide!=="coin";
 paint.visible=hide!=="paint";
 renderer.render(scene,camera);
 return {spin:coin.rotation.y, y:coin.position.y};
}"""


async def capture(folder):
    from PIL import Image
    from player1.gym import GymEnv

    records = {}
    async with GymEnv(GAME) as gym:
        await gym.reset(seed=42)
        await gym.page.evaluate(OBSERVE)
        for seed in SEEDS:
            for i, action in enumerate((None, *ACTIONS)):
                frame = await gym.step(action) if action else await gym.reset(seed=seed)
                key = f"{seed}-{i}"
                frame.image.save(folder / f"{key}-native.png")
                raw = await gym.page.evaluate("gameAPI.getState().game_state")
                coin = raw["entities"][0]
                for role in (*ROLES, "restored"):
                    pose = await gym.page.evaluate(MASK, {**coin, "hide": role})
                    path = folder / f"{key}-native-{role}.png"
                    await gym.page.locator("#display").screenshot(path=path)
                with Image.open(path) as restored:
                    if (
                        restored.convert("RGB").tobytes()
                        != frame.image.convert("RGB").tobytes()
                    ):
                        raise ValueError("Original restore changed RGB at " + key)
                records[key] = {
                    "x": raw["player"]["x"],
                    "z": raw["player"]["z"],
                    "ids": [e["id"] for e in raw["entities"]],
                    "coin": {k: coin[k] for k in ("id", "x", "z", "lane")} | pose,
                }
            print("Original", seed, flush=True)
            write(
                folder / "original.json",
                {"browser": gym.page.context.browser.version, "records": records},
            )


def replay(task=TASK, seeds=SEEDS, actions=ACTIONS):
    from playgrad.player_episode import Episode

    env = Episode(task)
    states = {}
    for seed in seeds:
        states[f"{seed}-0"] = env.reset(seed)
        for i, action in enumerate(actions, 1):
            states[f"{seed}-{i}"] = env.step(action)
    return states


def check(original, state):
    import math

    coin = state["coins"][0]
    height = 0.72 + 0.025 * math.sin(state["ticks"] * 0.1 + int(coin["id"][5:]))
    return (
        original["ids"] == [c["id"] for c in state["coins"]]
        and coin["id"] == original["coin"]["id"]
        and all(abs(original[k] - state[k]) < 1e-7 for k in ("x", "z"))
        and abs(original["coin"]["y"] - height) < 1e-7
        and all(
            abs(original["coin"][k] - coin[k]) < 1e-7
            for k in ("x", "z", "spin", "lane")
        )
    )


def omit(source, name, role):
    # Hide one solid in a local copy. Do not change the ground ring, road,
    # game state or renderer used for the unmodified frame.
    start, change = {
        ("before", "coin"): (
            "for(const coin of s.coins) {",
            "if(coin===s.coins[0])continue;",
        ),
        ("viewer", "coin"): (
            "const side=(oz-b)*c-(ox-a)*d<0?-1:1;",
            "if(coin===s.coins[0])continue;",
        ),
        ("before", "paint"): ("if(j%3===0)", "if(false)"),
        ("viewer", "paint"): ("for(let j=0;j<63;j++)", "for(let j=0;j<0;j++)"),
    }[(name, role)]
    if source.count(start) != 1:
        raise ValueError("Expected exactly one renderer hook for " + name + " " + role)
    return source.replace(start, start + change if role == "coin" else change)


def render(folder, states, prior, *, task=TASK, roles=ROLES, remove=omit):
    from PIL import Image
    from playwright.sync_api import sync_playwright

    from playgrad.pixels import JS, ROOT, config

    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--disable-gpu", "--disable-background-networking"]
        )
        page = browser.new_page(offline=True, service_workers="block")
        page.set_content('<canvas data-public="true"></canvas>')
        page.add_script_tag(
            content=(ROOT / "viewer.html")
            .read_text()
            .split("<script>", 1)[1]
            .split("function draw(){", 1)[0]
        )
        for name, path in (("before", prior), ("viewer", RENDERER)):
            src = path.read_text()
            cfg = config(task)
            script = JS
            if name == "before":
                # The previous public path reduced its 960x540 live canvas directly.
                cfg.update(width=960, height=540)
                script = JS.replace("(s.goal||s.coins||s.target)", "s.goal")
            for role in ("", *roles):
                page.add_script_tag(content=remove(src, name, role) if role else src)
                for key, state in states.items():
                    label = f"{key}-{name}" + ("-" + role if role else "")
                    data = page.evaluate(
                        script, {"states": [state], "config": cfg, "book": False}
                    )[0]
                    Image.frombytes("RGB", (96, 96), base64.b64decode(data)).save(
                        folder / f"{label}-low.png"
                    )
                    png = page.evaluate("canvas.toDataURL()")
                    (folder / f"{label}.png").write_bytes(
                        base64.b64decode(png.split(",")[1])
                    )
            print("Rendered", name, flush=True)
        for key in states:
            for role in ("", *roles):
                label = f"{key}-native" + ("-" + role if role else "")
                raw = (folder / f"{label}.png").read_bytes()
                url = "data:image/png;base64," + base64.b64encode(raw).decode()
                small = page.evaluate(
                    """async url=>{
                    const image=new Image(); image.src=url; await image.decode();
                    const c=document.createElement("canvas"); c.width=c.height=96;
                    const ctx=c.getContext("2d"); ctx.imageSmoothingQuality="high";
                    ctx.drawImage(image,0,0,96,96); return c.toDataURL();
                }""",
                    url,
                )
                (folder / f"{label}-low.png").write_bytes(
                    base64.b64decode(small.split(",")[1])
                )
        browser.close()


def overlap(a, b):
    """Measure mask intersection on the native pixel grid, including misses."""
    import numpy as np

    if a.shape != b.shape:
        h, w = a.shape
        ys = ((np.arange(h) + 0.5) * b.shape[0] / h).astype(int)
        xs = ((np.arange(w) + 0.5) * b.shape[1] / w).astype(int)
        b = b[np.ix_(ys, xs)]
    return {"intersection": int((a & b).sum()), "union": int((a | b).sum())}


def compare(
    folder,
    states,
    prior,
    dest,
    *,
    task=TASK,
    roles=ROLES,
    seeds=SEEDS,
    actions=ACTIONS,
    validate=check,
    frames=(0, 5, 9, 14, 19),
    sheet_name="lane",
):
    import numpy as np

    from scripts.render_duel import summary
    from scripts.render_metrics import arr, pair, stats

    data = read(folder / "original.json")
    if set(states) != set(data["records"]):
        raise ValueError("Unexpected original sequence")
    revision = dict(
        line.split() for line in Path("locks/sources.txt").read_text().splitlines()
    )["TencentARC/Player-1"]
    data.update(
        task=task,
        revision=revision,
        seeds=seeds,
        actions=actions,
        renderer=sha(RENDERER),
        pixels=sha("playgrad/pixels.py"),
        before=sha(prior),
        rgb={},
        masks={},
    )
    for key, state in states.items():
        if not validate(data["records"][key], state):
            raise ValueError("Changed simulation state at " + key)
        data["rgb"][key] = {}
        for size, v in (("full", ""), ("low", "-low")):
            images = {k: arr(folder / f"{key}-{k}{v}.png") for k in VARIANTS}
            for name, im in images.items():
                data["rgb"][key][size + "_" + name] = sha256(im.tobytes()).hexdigest()
            for role in roles:
                masks, anchors = {}, {}
                for k, im in images.items():
                    hidden = arr(folder / f"{key}-{k}-{role}{v}.png")
                    mask = np.max(np.abs(im.astype(np.int16) - hidden), axis=2) > 32
                    y, x = np.nonzero(mask)
                    anchors[k] = stats(
                        (x + 0.5) / mask.shape[1], (y + 0.5) / mask.shape[0]
                    )
                    masks[k] = mask
                for name in ("before", "viewer"):
                    group = data["masks"].setdefault(
                        f"{size}_{role}_{name}", {"rows": []}
                    )
                    group["rows"].append(
                        pair(
                            anchors["native"],
                            anchors[name],
                            822,
                            463,
                            case=key,
                            **overlap(masks["native"], masks[name]),
                        )
                    )
    for name, group in data["masks"].items():
        group["all"] = summary(group["rows"])
        group["pooled_iou"] = sum(r["intersection"] for r in group["rows"]) / sum(
            r["union"] for r in group["rows"]
        )
        print(
            name,
            {k: v for k, v in group["all"].items() if not isinstance(v, list)},
            flush=True,
        )
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "probes.json", data)
    sheet(folder, dest, frames, sheet_name)


def sheet(folder, dest, frames, sheet_name):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1320, 970), "#0d2133")
    pen = ImageDraw.Draw(image)
    for col, title in enumerate(
        ("Original Player-1", "Previous renderer", "Current renderer")
    ):
        pen.text((90 + 332 * col, 12), title, fill="white")
    pen.text((1094, 12), "96 x 96   Original  /  Current", fill="white")
    for row, i in enumerate(frames):
        key = f"42-{i}"
        y = 34 + 187 * row
        pen.text((10, y + 82), f"Step {i}", fill="#a8d4ef")
        for j, name in enumerate(VARIANTS):
            with Image.open(folder / f"{key}-{name}.png") as full:
                image.paste(
                    full.resize((324, 182), Image.Resampling.LANCZOS), (90 + 332 * j, y)
                )
        for j, name in enumerate(("native", "viewer")):
            with Image.open(folder / f"{key}-{name}-low.png") as low:
                image.paste(low, (1094 + 108 * j, y + 42))
    image.save(dest / f"{sheet_name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--measure-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        if not args.cached:
            asyncio.run(capture(args.folder))
        render(args.folder, json.load(sys.stdin), args.prior)
        return
    states = replay()
    if not args.measure_only:
        args.folder.mkdir(parents=True, exist_ok=args.cached)
        subprocess.run(
            [
                ".venv-player/bin/python",
                __file__,
                str(args.folder),
                "--prior",
                str(args.prior),
                "--worker",
            ]
            + (["--cached"] if args.cached else []),
            env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Player-1"},
            input=json.dumps(states),
            check=True,
            text=True,
            timeout=480,
        )
    compare(args.folder, states, args.prior, args.dest or args.folder)


if __name__ == "__main__":
    main()
