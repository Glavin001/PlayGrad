"""Evaluate the frozen original-runtime student on the existing PlayGrad viewer."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from playgrad import runtime
from playgrad.files import read, sha, write
from playgrad.pixels import Renderer
from playgrad.visual_loop import SHAPE, moments
from scripts.visual_client import actor
from scripts.visual_release import lines, paired

NATIVE = Path("reports/visual-native")


def resize(frame, schema):
    """Use the existing public view unmodified, resizing only for the input port."""
    h, w, _ = SHAPE[schema]
    return np.asarray(Image.fromarray(frame).resize((w, h), Image.Resampling.BILINEAR))


def compare_frame(folder, key, rgb):
    Image.fromarray(rgb).save(folder / (key + ".png"))
    original = np.asarray(Image.open(NATIVE / (key + ".png")))
    delta = np.abs(rgb.astype(np.int16) - original)
    a, b = moments(np.stack([original, rgb]))
    return {
        "mean_absolute_rgb_bytes": float(delta.mean()),
        "changed_pixel_fraction": float((delta.max(axis=2) > 0).mean()),
        "original_moments": a.tolist(),
        "viewer_moments": b.tolist(),
        "original_sha256": sha(NATIVE / (key + ".png")),
        "port_sha256": sha(folder / (key + ".png")),
    }


def reset_h4(row):
    level = runtime.thrust()
    state = level.reset()
    # Match the float32 Jax2D scene inputs. Retain the port's native precision
    # on subsequent transitions.
    if not row["named"]:
        x = np.float32(state["q"][3 * level.slots[4]])
        state["q"][3 * level.slots[6]] = float(x - np.float32(row["gap"]))
    state["v"][3 * level.slots[4]] = float(np.float32(row["vx"]))
    return state


def is_live(s):
    return not (s["terminated"] or s["truncated"])


def replay_h4(row):
    state = reset_h4(row)
    for strength in row["actions"]:
        if not is_live(state):
            break
        state = runtime.step(runtime.THRUST, state, [0, 0, 0, 0, strength, 0])
    # A stream ends at the original terminal. Never invent follow-up controls.
    return {
        "steps": state["step"],
        "event": state["event"],
        "return": state["score"],
        "pending": is_live(state),
    }


def h4(folder, viewer, images):
    rows = lines(NATIVE / "h4-actor.jsonl")
    states = [reset_h4(r) for r in rows]
    n = len(states)
    results = [
        {
            "gap": r["gap"],
            "vx": r["vx"],
            "named": r["named"],
            "replay": replay_h4(r),
            "actions": [],
        }
        for r in rows
    ]
    checks = [hashlib.sha256() for _ in rows]
    samples = {}
    rgb = np.zeros((n, *SHAPE["h4"]), np.uint8)
    with actor(NATIVE, "h4", n) as (act, _):
        for t in range(256):
            active = [i for i, s in enumerate(states) if is_live(s)]
            if not active:
                break
            frames = viewer.frames(runtime.THRUST, [states[i] for i in active])
            for i, frame in zip(active, frames, strict=True):
                rgb[i] = resize(frame, "h4")
                checks[i].update(rgb[i].tobytes())
            if 0 in active and t in (0, 5, 10, 15, 20, 25):
                key = f"h4-{t}"
                images[key] = compare_frame(folder, key, rgb[0])
                samples[t] = rgb.copy()
            outputs = act(rgb.tobytes())
            for i in active:
                states[i] = runtime.step(runtime.THRUST, states[i], outputs[i])
                results[i]["actions"].append(outputs[i][4])
            if t in (25, 63, 127, 191, 255):
                print(
                    "H4",
                    t + 1,
                    sum(is_live(s) for s in states),
                    "remaining",
                    flush=True,
                )
    for r, orig, s, digest in zip(results, rows, states, checks, strict=True):
        assert not is_live(s)
        k = min(len(r["actions"]), len(orig["actions"]))
        delta = np.abs(np.asarray(r["actions"][:k]) - orig["actions"][:k])
        r.update(
            event=s["event"],
            steps=s["step"],
            rgb_sha256=digest.hexdigest(),
            common_decisions=k,
            thrust_mae=float(delta.mean()),
            **{"return": s["score"]},
        )
    with (folder / "h4.jsonl").open("w") as stream:
        for row in results:
            print(json.dumps(row, allow_nan=False), file=stream)
    test = results[1:]
    mismatch = next(
        (i for i, r in enumerate(results) if r["event"] != rows[i]["event"]), None
    )
    if mismatch is not None:
        for t, sample in samples.items():
            if t < results[mismatch]["steps"]:
                Image.fromarray(sample[mismatch]).save(folder / f"port-case-{t}.png")
    return {
        "first_event_difference": mismatch,
        "episodes": len(test),
        "successes": sum(r["event"] == 1 for r in test),
        "hazards": sum(r["event"] == -1 for r in test),
        "timeouts": sum(r["event"] == 0 for r in test),
        "decisions": sum(r["steps"] for r in test),
        "mean_return": float(np.mean([r["return"] for r in test])),
        "named_event": results[0]["event"],
        "named_return": results[0]["return"],
        "native_replay_wins": sum(r["replay"]["event"] == 1 for r in test),
        "native_replay_pending": sum(r["replay"]["pending"] for r in test),
        "native_replay_mean_return": float(
            np.mean([r["replay"]["return"] for r in test])
        ),
        "mean_thrust_mae": float(np.mean([r["thrust_mae"] for r in test])),
        "win_rate_difference": paired(
            [int(r["event"] == 1) for r in test],
            [int(r["event"] == 1) for r in rows[1:]],
        ),
    }


def local_click(state, previous, action):
    # Convert documented absolute actions to the port's relative units using
    # only the known initial pointer position and the actor's own output.
    x, y, fire = action
    return runtime.step(runtime.AIM2D, state, [x - previous[0], y - previous[1], fire])


def gallery(folder, viewer, images):
    rows = [r for r in lines(NATIVE / "gallery.jsonl") if r["kind"] == "actor"]

    def new():
        return [runtime.reset(runtime.AIM2D, r["seed"], difficulty=3) for r in rows]

    states = new()
    replay = new()
    n = len(rows)
    positions = [[500, 500] for _ in rows]
    baseline = [[500, 500] for _ in rows]
    results = [{"seed": r["seed"], "steps": []} for r in rows]
    with actor(NATIVE, "aim", n) as (act, _):
        for t in range(4):
            rgb = np.stack(
                [resize(f, "aim") for f in viewer.frames(runtime.AIM2D, states)]
            )
            key = f"gallery-{t}"
            images[key] = compare_frame(folder, key, rgb[0])
            actions = act(rgb.tobytes())
            for i, command in enumerate(actions):
                native = rows[i]["steps"][t]["action"]
                replay[i] = local_click(replay[i], baseline[i], native)
                states[i] = local_click(states[i], positions[i], command)
                positions[i] = command[:2]
                baseline[i] = native[:2]
                results[i]["steps"].append(
                    {
                        "rgb": hashlib.sha256(rgb[i].tobytes()).hexdigest(),
                        "action": command,
                        "reward": states[i]["reward"],
                        "replay_reward": replay[i]["reward"],
                        "pointer_distance": float(
                            np.linalg.norm(np.subtract(command[:2], native[:2]))
                        ),
                    }
                )
    with (folder / "gallery.jsonl").open("w") as stream:
        for row in results:
            print(json.dumps(row, allow_nan=False), file=stream)
    return {
        "episodes": n,
        "decisions": 4 * n,
        "hits": sum(r["hits"] for r in states),
        "all_hit": sum(r["hits"] == 4 for r in states),
        "mean_return": float(np.mean([r["score"] for r in states])),
        "native_replay_hits": sum(r["hits"] for r in replay),
        "native_replay_mean_return": float(np.mean([r["score"] for r in replay])),
        "mean_pointer_distance": float(
            np.mean([s["pointer_distance"] for r in results for s in r["steps"]])
        ),
        "mean_initial_pointer_distance": float(
            np.mean([r["steps"][0]["pointer_distance"] for r in results])
        ),
        "return_difference": paired(
            [r["score"] for r in states],
            [sum(s["reward"] for s in r["steps"]) for r in rows],
        ),
    }


def main(folder):
    start = time.monotonic()
    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=False)
    source = read(NATIVE / "evaluation.json")
    tracked = [
        NATIVE / v
        for v in ("actor.npz", "visual_loop.py", "h4-actor.jsonl", "gallery.jsonl")
    ]
    for item in tracked:
        assert sha(item) == source["sha256"][item.name]
    tracked.extend(
        Path("playgrad") / p
        for p in ("pixels.py", "viewer.html", "runtime.py", "aim2d.py", "levels.py")
    )
    hashes = {str(f): sha(f) for f in tracked}
    images = {}
    with Renderer() as viewer:
        results = {
            "chromium": viewer.chromium,
            "gallery": gallery(dest, viewer, images),
            "h4": h4(dest, viewer, images),
        }
    results.update(source_sha256=hashes, elapsed=time.monotonic() - start)
    write(dest / "frames.json", images)
    write(dest / "evaluation.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
