"""Check viewer hit rectangles against native browser entities and port pointer rules."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from playgrad.files import write
from playgrad.pixels import JS, ROOT, config

GAME = "base_2d_ui_crafting"


def slots(obs):
    out = {}
    for e in obs.info["state"]["game_state"]["entities"]:
        i = e.get("index", 0)
        if e["type"] == "equipment":
            i = ["head", "chest", "legs", "feet", "offhand"].index(e["slot_id"])
        out[(e["type"], i)] = [e["x"], e["y"], e["width"], e["height"]]
    return out


async def native(jobs):
    from player1.gym import GymEnv

    sessions = {}
    async with GymEnv(GAME) as gym:
        for mode, seed in jobs["seeds"].items():
            obs = await gym.reset(seed=seed)
            sessions[mode] = slots(obs)
            if mode == "equipment":
                continue
            for index, (kind, i) in enumerate(
                (("book_toggle", 0), ("book_category", 1), ("book_category", 2))
            ):
                x, y, w, h = slots(obs)[kind, i]
                player = obs.info["state"]["game_state"]["player"]
                dx = round((x + w / 2 - player["cursor_x"]) / 1.28)
                dy = round((y + h / 2 - player["cursor_y"]) / 0.72)
                obs = await gym.step(
                    {
                        "type": "game_step_action",
                        "id": "control",
                        "duration_ms": 200,
                        "mouse": {"mode": "relative", "dx": dx, "dy": dy},
                        "mouse_click": {"button": "left"},
                    }
                )
                sessions[f"{mode}-{index}"] = slots(obs)
    return sessions


def worker():
    from playwright.sync_api import sync_playwright

    jobs = json.load(sys.stdin)
    reference = asyncio.run(native(jobs))
    results = {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(offline=True, service_workers="block")
        page.set_content('<canvas data-public="true"></canvas>')
        page.add_script_tag(
            content=(ROOT / "viewer.html")
            .read_text()
            .split("<script>", 1)[1]
            .split("function draw(){", 1)[0]
        )
        for pkg in ("twod", "threed"):
            page.add_script_tag(content=(ROOT / pkg / "renderer.js").read_text())
        for name, state, expected in jobs["cases"]:
            page.evaluate(
                JS,
                {
                    "config": config("player1/" + GAME),
                    "states": [state],
                    "scene": None,
                    "book": False,
                },
            )
            actual = {
                (o["kind"], o["index"]): [o[k] for k in ("x", "y", "w", "h")]
                for o in page.evaluate("regions")
            }
            logical = {(kind, i): [x, y, s, s] for kind, i, x, y, s in expected}
            assert actual == logical, name
            if name in reference and actual != reference[name]:
                raise ValueError(
                    (
                        name,
                        [
                            (k, actual.get(k), reference[name].get(k))
                            for k in set(actual) | set(reference[name])
                            if actual.get(k) != reference[name].get(k)
                        ][:4],
                    )
                )
            results[name] = {
                "regions": len(actual),
                "native_verified": name in reference,
            }
        browser.close()
    print(json.dumps({"seeds": jobs["seeds"], "cases": results}))


def collect():
    from playgrad import craft

    seeds = {}
    for seed in [42, *range(100)]:
        seeds.setdefault(craft.reset(seed)["mode"], seed)
        if len(seeds) == 4:
            break
    jobs = {"seeds": seeds, "cases": []}
    for mode, seed in seeds.items():
        for template in ("bench_left", "bench_right", "book_right", "inventory_upper"):
            start = dict(craft.reset(seed), template=template)
            items = {mode: start}
            if start["book"]:
                opened = craft.step(start, {"kind": "book_toggle"})
                for i in range(3):
                    items[f"{mode}-{i}"] = craft.step(
                        opened, {"kind": "book_category", "index": i}
                    )
            for name, state in items.items():
                suffix = "" if template == "bench_left" else "." + template
                jobs["cases"].append([name + suffix, state, list(craft.regions(state))])
    proc = subprocess.run(
        [".venv-player/bin/python", __file__, "--worker"],
        env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Player-1"},
        text=True,
        input=json.dumps(jobs),
        stdout=subprocess.PIPE,
        check=True,
        timeout=75,
    )
    return json.loads(proc.stdout)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker()
    else:
        write(Path(sys.argv[1]), collect())
