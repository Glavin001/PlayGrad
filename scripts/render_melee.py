"""Measure visible melee weapons by ablation on paused, same-action frames."""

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
from reference.player_inputs import LEFT, cmd, relative

GAME = "base_3d_melee_arena"
TASK = "player1/" + GAME
SEEDS = (42, 7, 23, 37, 57, 2078)
ACTIONS = (
    cmd(ms=17, mouse_click=LEFT),
    *(cmd("wait", 17) for _ in range(9)),
    cmd(ms=100, key_tap=[" "], key_hold=["d"]),
    cmd(ms=200, mouse=relative(100, 24)),
    cmd(ms=200, mouse=relative(-100, -24)),
    cmd(ms=200, key_hold=["w"]),
    *(cmd("wait", 200) for _ in range(5)),
)

# Observe Three's render callback without changing the original control loop.
# The temporary visibility change is undone before any subsequent game step.
OBSERVE = """() => {
  const previous=THREE.Scene.prototype.onBeforeRender;
  THREE.Scene.prototype.onBeforeRender=function(renderer,scene,camera,...args){
    if(camera.isPerspectiveCamera&&renderer.domElement.id==="display")
      window.lastView={renderer,scene,camera};
    return previous.call(this,renderer,scene,camera,...args);
  };
}"""
MASK = """({x,z,hide})=>{
  const {renderer,scene,camera}=lastView;
  let players=0;
  scene.traverse(root=>{
    const visual=root.userData.meleeVisual;
    if(!visual)return;
    const player=Math.hypot(root.position.x-x,root.position.z-z)<1e-6;
    if(player)players++;
    visual.sword.visible=hide!==(player?"player":"opponent");
  });
  if(players!==1)throw Error("expected one player");
  renderer.render(scene,camera);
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
                player = raw["player"]
                records[key] = {
                    "player": player,
                    "enemies": [e for e in raw["entities"] if e["type"] == "enemy"],
                }
                for role in ("player", "opponent", "restored"):
                    await gym.page.evaluate(MASK, {**player, "hide": role})
                    path = folder / f"{key}-native-{role}.png"
                    await gym.page.locator("#display").screenshot(path=path)
                with Image.open(path) as restored:
                    assert (
                        restored.convert("RGB").tobytes()
                        == frame.image.convert("RGB").tobytes()
                    ), key
            print("Original", seed, flush=True)
            write(
                folder / "original.json",
                {"browser": gym.page.context.browser.version, "records": records},
            )


def replay():
    from playgrad.player_episode import Episode

    env = Episode(TASK)
    states = {}
    for seed in SEEDS:
        states[f"{seed}-0"] = env.reset(seed)
        for i, action in enumerate(ACTIONS, 1):
            states[f"{seed}-{i}"] = env.step(action)
    return states


ROLES = ("player", "opponent")
RENDERER = Path("playgrad/threed/renderer.js")


def render(folder, states, prior):
    from PIL import Image
    from playwright.sync_api import sync_playwright

    from playgrad.pixels import JS, ROOT, config

    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--disable-gpu", "--disable-background-networking"]
        )
        page = browser.new_page(offline=True, service_workers="block")
        page.set_content('<canvas data-public="true"></canvas>')
        source = (
            (ROOT / "viewer.html")
            .read_text()
            .split("<script>", 1)[1]
            .split("function draw(){", 1)[0]
        )
        page.add_script_tag(content=source)

        def draw(key, state, label):
            data = page.evaluate(
                JS, {"states": [state], "config": config(TASK), "book": False}
            )[0]
            Image.frombytes("RGB", (96, 96), base64.b64decode(data)).save(
                folder / f"{key}-{label}-low.png"
            )
            png = page.evaluate("canvas.toDataURL()")
            (folder / f"{key}-{label}.png").write_bytes(
                base64.b64decode(png.split(",")[1])
            )

        # A counterfactual changes only the player swing phase. The old
        # renderer had no player weapon or third-person attack pose.
        for name, renderer in [("before", prior), ("viewer", RENDERER)]:
            page.add_script_tag(content=renderer.read_text())
            for key, state in states.items():
                attacking = state["attack_state"] != "idle"
                draw(key, state, name)
                if attacking:
                    draw(key, dict(state, attack_state="idle", phase=0), name + "-idle")

        # Test-local removal of just the weapon. No production debug switch.
        hook = "function blade(t,w,d){"
        source = RENDERER.read_text()
        assert source.count(hook) == 1
        for role in ROLES:
            condition = "player" if role == "player" else "!player"
            page.add_script_tag(
                content=source.replace(hook, f"if({condition})return;" + hook)
            )
            for key, state in states.items():
                draw(key, state, "viewer-" + role)
        for key in states:
            for suffix in ("", "-player", "-opponent"):
                image = folder / f"{key}-native{suffix}.png"
                small = page.evaluate(
                    """async url=>{
                    const image=new Image(); image.src=url; await image.decode();
                    const c=document.createElement("canvas"); c.width=c.height=96;
                    const ctx=c.getContext("2d"); ctx.imageSmoothingQuality="high";
                    ctx.drawImage(image,0,0,96,96); return c.toDataURL();
                }""",
                    "data:image/png;base64,"
                    + base64.b64encode(image.read_bytes()).decode(),
                )
                image.with_name(image.stem + "-low.png").write_bytes(
                    base64.b64decode(small.split(",")[1])
                )
        browser.close()


def visible(rgb, hidden):
    import numpy as np

    from scripts.render_metrics import stats

    h, w, _ = rgb.shape
    y, x = np.nonzero(np.max(np.abs(rgb.astype(np.int16) - hidden), axis=2) > 32)
    return stats((x + 0.5) / w, (y + 0.5) / h)


def check(original, state):
    import math

    failures = []

    def verify(entity, prefix, actual):
        for k, v in actual.items():
            if not (
                math.isclose(entity[k], v, abs_tol=1e-7)
                if type(v) == float
                else entity[k] == v
            ):
                failures.append([prefix, k, entity[k], v])

    verify(
        original["player"],
        "player",
        {
            "x": state["x"],
            "z": state["z"],
            "yaw": state["yaw"],
            "camera_pitch": state["pitch"],
            "attack_state": state["attack_state"],
            "attack_phase_remaining_ms": math.floor(0.5 + state["phase"] * 1000),
            "dodging": bool(state["dodge"]),
            "staggered": bool(state["stagger"]),
        },
    )
    enemies = {e["id"]: e for e in original["enemies"]}
    if set(enemies) != {e["id"] for e in state["enemies"]}:
        failures.append("enemy identities")
    for e in state["enemies"]:
        if e["id"] in enemies:
            verify(
                enemies[e["id"]],
                e["id"],
                {
                    k: e[k]
                    for k in ("x", "z", "heading", "combat_state", "radius", "health")
                },
            )
    return failures


def compare(folder, states, dest, prior):
    import numpy as np
    from PIL import Image, ImageDraw

    from scripts.render_duel import summary
    from scripts.render_metrics import arr, pair

    native = read(folder / "original.json")
    revision = dict(
        line.split() for line in Path("locks/sources.txt").read_text().splitlines()
    )["TencentARC/Player-1"]
    data = {
        "task": TASK,
        "seeds": SEEDS,
        "actions": ACTIONS,
        "browser": native["browser"],
        "records": native["records"],
        "revision": revision,
        "renderer": sha(RENDERER),
        "before": sha(prior),
        "failures": {},
        "rgb": {},
        "masks": {},
        "response": {},
    }
    for key, state in states.items():
        errors = check(native["records"][key], state)
        if errors:
            data["failures"][key] = errors
        data["rgb"][key] = {}
        for size, v in (("full", ""), ("low", "-low")):
            a, b = (
                arr(folder / f"{key}-{prefix}{v}.png")
                for prefix in ("native", "viewer")
            )
            for label, image in (("native", a), ("viewer", b)):
                data["rgb"][key][size + "_" + label] = sha256(
                    image.tobytes()
                ).hexdigest()
            for role in ROLES:
                group = data["masks"].setdefault(size + "_" + role, {"rows": []})
                ta = visible(a, arr(folder / f"{key}-native-{role}{v}.png"))
                tb = visible(b, arr(folder / f"{key}-viewer-{role}{v}.png"))
                group["rows"].append(pair(ta, tb, 822, 463, case=key))
            if state["attack_state"] != "idle":
                for ver in ("before", "viewer"):
                    p, q = (
                        arr(folder / f"{key}-{ver}{suffix}{v}.png")
                        for suffix in ("", "-idle")
                    )
                    data["response"].setdefault(size + "_" + ver, {})[key] = visible(
                        p, q
                    )["pixels"]
    for name, group in data["masks"].items():
        group["all"] = summary(group["rows"])
        print(name, group["all"])
    print("mismatched frames", len(data["failures"]))
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "probes.json", data)
    sheet = Image.new("RGB", (1452, 808), "#102133")
    pen = ImageDraw.Draw(sheet)
    for col, label in enumerate(
        (
            "Original",
            "Previous",
            "Current",
            "Original weapon pixels",
            "Current weapon pixels",
        )
    ):
        pen.text((105 + col * 228, 13), label, fill="white")
    pen.text((1244, 13), "96 x 96   Original  /  Current", fill="white")
    for row, (i, label) in enumerate(
        (
            (0, "Ready"),
            (1, "Windup"),
            (3, "Active"),
            (6, "Recovery"),
            (11, "Dodge"),
            (18, "Close"),
        )
    ):
        key = f"42-{i}"
        y = 38 + 128 * row
        pen.text((14, y + 55), label, fill="#99bffa")
        for col, variant in enumerate(
            ("native", "before", "viewer", "native", "viewer")
        ):
            path = folder / f"{key}-{variant}.png"
            im = Image.open(path).convert("RGB")
            if col >= 3:
                rgb = arr(path).astype(np.int16)
                result = np.full_like(rgb, (24, 42, 61))
                for role, color in zip(
                    ROLES, [(125, 242, 191), (255, 183, 94)], strict=True
                ):
                    mask = (
                        np.max(
                            np.abs(rgb - arr(folder / f"{key}-{variant}-{role}.png")),
                            axis=2,
                        )
                        > 32
                    )
                    result[mask] = color
                im = Image.fromarray(result.astype(np.uint8))
            sheet.paste(
                im.resize((224, 126), Image.Resampling.LANCZOS), (104 + 228 * col, y)
            )
        for col, name in enumerate(("native", "viewer")):
            with Image.open(folder / f"{key}-{name}-low.png") as compact:
                sheet.paste(compact, (1244 + 100 * col, y + 15))
    sheet.save(dest / "swords.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--measure-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        if not args.cached:
            asyncio.run(capture(args.folder))
        render(args.folder, json.load(sys.stdin), args.prior)
    else:
        states = replay()
        if not args.measure_only:
            args.folder.mkdir(parents=True, exist_ok=args.cached)
            subprocess.run(
                [
                    ".venv-player/bin/python",
                    __file__,
                    str(args.folder),
                    "--worker",
                    "--prior",
                    str(args.prior),
                ]
                + (["--cached"] if args.cached else []),
                env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Player-1"},
                input=json.dumps(states),
                text=True,
                check=True,
                timeout=360,
            )
        compare(args.folder, states, args.dest or args.folder, args.prior)
