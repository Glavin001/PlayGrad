"""Frozen RGB transfer in the native, self-contained Mistline browser game."""

import argparse
import base64
import gzip
import hashlib
import json
import platform
import random
import shutil
import statistics
import tempfile
import time
import zipfile
from pathlib import Path

from scripts.visual_client import actor

ROOT = Path("scenarios/mistline")
GAME = ROOT / "index.html"
LOCK = ROOT / "protocol.json"
PARENT = Path("reports/visual-native")
OUT = Path("reports/mistline")
N = 100
TURNS = 8
GOAL = 5
METHODS = ("actor", "initial", "stale")
INPUTS = (
    GAME,
    Path(__file__),
    Path("scripts/visual_client.py"),
    *(
        PARENT / f
        for f in (
            "actor.zip",
            "actor.npz",
            "initial.npz",
            "visual_loop.py",
            "fit.json",
            "evaluation.json",
        )
    ),
)
BOOTSTRAP = 769013


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def key(index):
    return int(sha(f"Mistline/evaluation/v1/{index}".encode())[:8], 16)


def protocol():
    return {
        "game": "Mistline v1",
        "license": "MIT, original code and procedural artwork",
        "objective": "Send at least five signals over eight decisions. One point for each direct hit on the active buoy. Misses leave it drifting. A hit activates another relay.",
        "mapping": "Unmodified aim schema, 224x126 RGB bytes at each decision, x/y integers 0..1000 mapped to canvas width/height, click bit, 200 ms simulation time per turn.",
        "horizon": TURNS,
        "success": GOAL,
        "radius_px": 9.5,
        "access": "Reset marker plus RGB only. No labels, state, seed, rewards or simulator gradients to actor.",
        "source_commit": "2b0386c3ec2e5382e0ee8ee8c28ffc6a0a0f360d",
        "pretraining": "Completed before this scenario was authored. No target training or adaptation.",
        "methods": list(METHODS),
        "comparisons": "Frozen versus the saved untrained initialization and versus the same frozen model repeating its first observation.",
        "primary": "Fraction of episodes reaching five signals.",
        "secondary": "Mean signals per episode. No pooling with source tasks.",
        "interval": "Percentile 95% paired bootstrap of held-out scenarios, 10000 replicates, one training initialization.",
        "bootstrap_seed": BOOTSTRAP,
        "evaluation_seeds": [key(i) for i in range(N)],
        "split_owner": "Evaluation only. No target train or validation examples. Display demo uses first listed seed without selection.",
        "stream_xor": {
            "generation": 0x4538BC21,
            "dynamics": 0x73BD1B49,
            "render": 0xD230A777,
        },
        "files": {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in INPUTS},
    }


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def check():
    frozen = json.loads(LOCK.read_text())
    if frozen != protocol():
        raise ValueError("locked game, actor, evaluator or protocol changed")
    seeds = frozen["evaluation_seeds"]
    if len(set(seeds)) != N or set(seeds) & (
        set(range(314000, 314024)) | set(range(720000, 720100)) | {13001}
    ):
        raise ValueError("repeated target seed or collision with source gallery split")
    return frozen


def unpack(directory):
    with zipfile.ZipFile(PARENT / "actor.zip") as z:
        for name in ("visual_loop.py", "actor.npz"):
            data = z.read(name)
            if data != (PARENT / name).read_bytes():
                raise ValueError("packaged actor mismatch")
            (directory / name).write_bytes(data)
    shutil.copyfile(PARENT / "initial.npz", directory / "initial.npz")


def interval(diffs):
    rng = random.Random(BOOTSTRAP)
    samples = sorted(sum(rng.choices(diffs, k=N)) / N for _ in range(10000))
    return {"mean": statistics.mean(diffs), "paired_95": [samples[249], samples[9749]]}


def summarize(episodes):
    results, delta = {}, {}
    for method in METHODS:
        panel = episodes[method]
        if [row["seed"] for row in panel] != [key(i) for i in range(N)]:
            raise ValueError("incomplete or unmatched seed panel")
        results[method] = {
            "wins": sum(e["success"] for e in panel),
            "mean_signals": statistics.mean(e["score"] for e in panel),
            "clicks": sum(t["action"][2] for e in panel for t in e["turns"]),
            "score_counts": [
                sum(e["score"] == v for e in panel) for v in range(TURNS + 1)
            ],
        }
    for control in METHODS[1:]:
        delta[control] = {
            k: interval(
                [
                    a[k] - b[k]
                    for a, b in zip(episodes["actor"], episodes[control], strict=True)
                ]
            )
            for k in ("success", "score")
        }
    return {
        "episodes_per_method": N,
        "decisions": len(METHODS) * N * TURNS,
        "results": results,
        "frozen_minus": delta,
    }


def run(page, method, seed, act, save):
    page.evaluate("s=>mistline.reset(s)", seed)
    act()
    turns = []
    total = 0
    for t in range(TURNS):
        frame = base64.b64decode(page.evaluate("()=>mistline.rgb()"), validate=True)
        if len(frame) != 224 * 126 * 3:
            raise ValueError("invalid image shape")
        if t == 0:
            first = frame
        raw = first if method == "stale" else frame
        if save:
            png = page.evaluate(
                "()=>document.querySelector('canvas').toDataURL('image/png').split(',')[1]"
            )
            (OUT / f"frame-{t}.png").write_bytes(base64.b64decode(png))
        decision = act(raw)[0]
        result = page.evaluate("a=>mistline.step(a)", decision)
        total += result["reward"]
        if (
            result["score"] != total
            or result["reward"] not in (0, 1)
            or result["done"] != (t + 1 == TURNS)
            or result["success"] != (t + 1 == TURNS and total >= GOAL)
        ):
            raise ValueError("native outcome mismatch")
        turns.append(
            {"rgb": sha(frame), "sent": sha(raw), "action": decision, **result}
        )
    return {"seed": seed, "turns": turns, "score": total, "success": result["success"]}


def demo(episode):
    data = {
        "seed": episode["seed"],
        "actions": [row["action"] for row in episode["turns"]],
    }
    src = GAME.read_text()
    marker = 'id="recording">null</script>'
    if src.count(marker) != 1:
        raise ValueError("missing demo data element")
    return src.replace(marker, 'id="recording">' + json.dumps(data) + "</script>")


def evaluate():
    from playwright.sync_api import sync_playwright

    start = time.monotonic()
    p = check()
    OUT.mkdir(exist_ok=True, parents=True)
    episodes, timing = {}, {}
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as driver:
        folder = Path(temp)
        unpack(folder)
        browser = driver.chromium.launch(headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1152, "height": 850}, offline=True)
        page.goto(GAME.resolve().as_uri())
        for method in METHODS:
            panel = []
            with actor(
                folder, "aim", 1, "initial" if method == "initial" else "actor"
            ) as (act, times):
                for i, seed in enumerate(p["evaluation_seeds"]):
                    ep = run(page, method, seed, act, save=method == "actor" and i == 0)
                    panel.append(ep)
            timing[method] = {
                "calls": len(times),
                "median_ms": statistics.median(times),
                "p95_ms": sorted(times)[int(0.95 * len(times)) - 1],
            }
            episodes[method] = panel
        chromium = browser.version
        browser.close()
    starts = [[ep["turns"][0]["rgb"] for ep in panel] for panel in episodes.values()]
    if len(set(starts[0])) != N or starts[0] != starts[1] or starts[1] != starts[2]:
        raise ValueError("repeated or unpaired starting frames")
    summary = summarize(episodes)
    log = OUT / "episodes.json.gz"
    log.write_bytes(
        gzip.compress(
            json.dumps(episodes, sort_keys=True, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    replay = OUT / "play.html"
    replay.write_text(demo(episodes["actor"][0]))
    write(
        OUT / "evaluation.json",
        {
            **summary,
            "lock": digest(LOCK),
            "episodes": digest(log),
            "demo": digest(replay),
            "first_seed": key(0),
            "unique_initial_rgb": len(set(starts[0])),
            "browser": chromium,
            "python": platform.python_version(),
            "platform": platform.machine(),
            "backend": "native browser canvas and isolated NumPy CPU actor",
            "training_steps_on_target": 0,
            "source_elapsed_seconds": json.loads(
                (PARENT / "evaluation.json").read_text()
            )["elapsed"],
            "actor_round_trip": timing,
            "evaluation_seconds": time.monotonic() - start,
            "cloud_charge_usd": 0,
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    if args.lock:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        write(LOCK, protocol())
    else:
        evaluate()
