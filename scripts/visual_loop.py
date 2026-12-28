"""Bounded, CPU-only shared student with two untouched original runtimes."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from playgrad.files import read, sha, write
from playgrad.supervisor import run


def process(env, script, *args):
    upstream = {"kinetix": "Kinetix", "player": "Player-1"}[env]
    root = Path.cwd()
    path = f"{root}:{root / 'upstream' / upstream}"
    subprocess.run(
        [f".venv-{env}/bin/python", f"scripts/visual_{script}.py", *map(str, args)],
        env={**os.environ, "PYTHONPATH": path},
        check=True,
    )


def train(out, n, labels):
    start = time.monotonic()
    process("player", "gallery", "collect", out, labels)
    process("kinetix", "physics", out, n, n + 1)
    process("player", "gallery", "evaluate", out, n)
    import numpy as np
    from PIL import Image

    from playgrad.visual_loop import Actor

    timing = {}
    for schema, file in [("h4", "h4-0.png"), ("aim", "gallery-0.png")]:
        actor = Actor(out / "actor.npz", schema)
        rgb = np.asarray(Image.open(out / file))
        for _ in range(16):
            actor(rgb)
        samples = []
        for _ in range(200):
            tick = time.perf_counter_ns()
            actor(rgb)
            samples.append((time.perf_counter_ns() - tick) / 1e6)
        timing[schema] = dict(
            zip(
                ("p50_ms", "p95_ms"),
                np.percentile(samples, [50, 95]).tolist(),
                strict=True,
            )
        )
    files = list(out.glob("*.jsonl")) + [
        out / k
        for k in [
            "actor.npz",
            "initial.npz",
            "visual_loop.py",
            "gallery.rgb",
            "h4-labels.npz",
        ]
    ]
    report = {
        "sha256": {f.name: sha(f) for f in files},
        "latency": timing,
        "elapsed": time.monotonic() - start,
        "gallery": read(out / "gallery.json"),
        "h4": read(out / "h4.json"),
    }
    write(out / "evaluation.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--labels", type=int, default=24)
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if min(args.n, args.labels) < 1:
        p.error("positive panel sizes required")
    if args.worker:
        train(args.out, args.n, args.labels)
    else:
        print(run([sys.executable, __file__, *sys.argv[1:], "--worker"], args.out))
