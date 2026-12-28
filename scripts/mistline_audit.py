"""Verify Mistline transcripts, isolated actor actions, playback and controls."""

import base64
import gzip
import json
import math
import tempfile
from pathlib import Path

from scripts.mistline import (
    GAME,
    GOAL,
    LOCK,
    METHODS,
    OUT,
    TURNS,
    N,
    check,
    demo,
    digest,
    run,
    sha,
    summarize,
    unpack,
    write,
)
from scripts.visual_client import actor


def evidence():
    protocol = check()
    evaluation = json.loads((OUT / "evaluation.json").read_text())
    if evaluation["lock"] != digest(LOCK) or evaluation["episodes"] != digest(
        OUT / "episodes.json.gz"
    ):
        raise ValueError("invalid experiment or transcript digest")
    logs = json.loads(gzip.decompress((OUT / "episodes.json.gz").read_bytes()))
    player = OUT / "play.html"
    if (
        digest(player) != evaluation["demo"]
        or demo(logs["actor"][0]) != player.read_text()
    ):
        raise ValueError("player deviates from locked page or demo")
    summary = summarize(logs)
    if any(evaluation[k] != v for k, v in summary.items()):
        raise ValueError("recomputed metrics differ")
    initial_frames = set()
    for i, seed in enumerate(protocol["evaluation_seeds"]):
        first = logs["actor"][i]["turns"][0]["rgb"]
        if first in initial_frames:
            raise ValueError("duplicate initial RGB")
        initial_frames.add(first)
        for method in METHODS:
            ep = logs[method][i]
            if (
                ep["seed"] != seed
                or len(ep["turns"]) != TURNS
                or ep["turns"][0]["rgb"] != first
            ):
                raise ValueError("incorrect pairing")
            score = 0
            for t, row in enumerate(ep["turns"]):
                x, y, click = row["action"]
                if (
                    not all(type(v) is int and 0 <= v <= 1000 for v in (x, y, click))
                    or click > 1
                ):
                    raise ValueError("invalid native action")
                if row["sent"] != (first if method == "stale" else row["rgb"]):
                    raise ValueError("wrong actor input")
                if method == "stale" and row["action"] != ep["turns"][0]["action"]:
                    raise ValueError("stale control action drift")
                if row["reward"] not in (0, 1) or row["reward"] > click:
                    raise ValueError("invalid reward")
                score += row["reward"]
                if (
                    row["score"] != score
                    or row["done"] != (t + 1 == TURNS)
                    or row["success"] != (t + 1 == TURNS and score >= GOAL)
                ):
                    raise ValueError("native score inconsistency")
            if ep["success"] != (score >= GOAL) or ep["score"] != score:
                raise ValueError("outcome mismatch")
    return logs


def integration():
    from PIL import Image
    from playwright.sync_api import sync_playwright

    logs = evidence()
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        unpack(folder)
        browser = pw.chromium.launch(headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1152, "height": 850}, offline=True)
        page.goto(GAME.resolve().as_uri())
        for method in METHODS:
            with actor(
                folder, "aim", 1, "initial" if method == "initial" else "actor"
            ) as (act, _):
                for ep in logs[method]:
                    observed = run(page, method, ep["seed"], act, False)
                    if observed != ep:
                        raise ValueError(
                            f"round-trip divergence for {method}, {ep['seed']}"
                        )

        # The inference processes have exited. The remaining checks exercise
        # browser controls and never provide target data to any actor.
        demo_ep = logs["actor"][0]
        page.goto((OUT / "play.html").resolve().as_uri())
        page.screenshot(path=OUT / "watch.png")
        frame_digests = []
        for i, row in enumerate(demo_ep["turns"]):
            path = OUT / f"frame-{i}.png"
            raw = Image.open(path).convert("RGB").tobytes()
            if sha(raw) != row["sent"]:
                raise ValueError("saved frame differs from RGB input")
            frame_digests.append(digest(path))
            page.locator("#next").click()
            if i < TURNS - 1:
                displayed = base64.b64decode(page.evaluate("()=>mistline.rgb()"))
                if sha(displayed) != demo_ep["turns"][i + 1]["rgb"]:
                    raise ValueError("interactive replay divergence")
        if page.locator("#score").inner_text().split()[0] != str(demo_ep["score"]):
            raise ValueError("displayed score differs")
        page.locator("#back").click()
        if (
            sha(base64.b64decode(page.evaluate("()=>mistline.rgb()")))
            != demo_ep["turns"][-1]["rgb"]
        ):
            raise ValueError("undo did not restore the last public frame")

        # Disjoint mechanical fixture. Uses known centers only to exercise
        # manual pointer mapping, native hit detection and success UI.
        page.goto(GAME.resolve().as_uri())
        box = page.locator("canvas").bounding_box()
        page.evaluate("()=>mistline.reset(13001)")
        page.locator("#pass").click()
        page.locator("#back").click()
        for _ in range(TURNS):
            x, y = page.evaluate("()=>[active().x, active().y]")
            page.mouse.click(
                box["x"] + box["width"] * x / 224, box["y"] + box["height"] * y / 126
            )
        if page.locator("#score").inner_text().split()[0] != "8":
            raise ValueError("manual input failed the disjoint fixture")
        browser.close()

    x, y, _ = demo_ep["turns"][0]["action"]
    # Manually read from frame-0.png, for interpretation after the test.
    first_click = [224 * x / 1000, 126 * y / 1000]
    return {
        "independent_round_trip_episodes": N * len(METHODS),
        "equal_frame_action_reward_steps": N * TURNS * len(METHODS),
        "repeated_trials_counted_as_independent": False,
        "actor_observation": "One reset opcode then 8 RGB messages of 84672 bytes. No state or reward.",
        "actor_response": "x, y and click. Validated against locked command ranges and replayed natively.",
        "demo_png_sha256": frame_digests,
        "demo_undo_passed": True,
        "control_fixture": {
            "seed": 13001,
            "center_clicks": 8,
            "signals": 8,
            "white_box": True,
            "in_evaluation": False,
        },
        "demo_first_click_px": first_click,
        "first_visible_buoy_approx_px": [172, 91],
        "first_offset_approx_px": math.dist(first_click, [172, 91]),
    }


if __name__ == "__main__":
    audit = integration()
    write(OUT / "audit.json", audit)
    print(json.dumps(audit, indent=2))
