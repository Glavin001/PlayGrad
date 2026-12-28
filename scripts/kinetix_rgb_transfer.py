"""Repeat the archived H4 RGB transfer diagnostic with the Kinetix training camera."""

import argparse
from pathlib import Path

from playgrad import runtime
from playgrad.files import sha, write
from playgrad.kinetix_pixels import Camera
from scripts.visual_transfer import NATIVE, h4, lines


class View:
    def __init__(self):
        self.camera = Camera(runtime.thrust().scene)

    def frames(self, task, states):
        if task != runtime.THRUST:
            raise ValueError(task)
        return self.camera.frames(states)


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)
    images = {}
    metrics = h4(out, View(), images)
    original = lines(NATIVE / "h4-actor.jsonl")
    legacy = lines(Path("reports/visual-transfer/h4.jsonl"))
    camera = lines(out / "h4.jsonl")
    if not len(original) == len(legacy) == len(camera) == 101:
        raise ValueError("Incomplete panel")
    for rows in zip(original, legacy, camera, strict=True):
        if len({(row["named"], row["gap"], row["vx"]) for row in rows}) != 1:
            raise ValueError("Different starts")
    for key in ("rgb_sha256", "event", "steps"):
        metrics["different_" + key] = [
            i for i, (a, b) in enumerate(zip(original, camera, strict=True)) if a[key] != b[key]
        ]
    metrics["changed_events_from_inspector"] = [
        i for i, (a, b) in enumerate(zip(legacy, camera, strict=True)) if a["event"] != b["event"]
    ]
    sources = [
        NATIVE / "actor.npz",
        NATIVE / "visual_loop.py",
        NATIVE / "h4-actor.jsonl",
        Path("reports/visual-transfer/h4.jsonl"),
        Path("playgrad/kinetix_pixels.py"),
        Path("scripts/visual_transfer.py"),
        Path("scripts/kinetix_rgb_transfer.py"),
    ]
    write(
        out / "result.json",
        {
            "metrics": metrics,
            "frames": images,
            "inputs": {str(p): sha(p) for p in sources},
            "rollouts_sha256": sha(out / "h4.jsonl"),
        },
    )
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    evaluate(parser.parse_args().out)
