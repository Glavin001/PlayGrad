"""Fixed 1,024-scene expansion using the original 128-scene scoring code."""

import argparse
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from playgrad.files import sha, write

ROOT = Path("runs/procedural-expanded")
OUT = Path("reports/procedural-expanded")
N = 1024
SOURCES = (
    "locks/sources.txt",
    "scripts/procedural_controls.py",
    "scripts/procedural_draws.py",
    "scripts/procedural_expanded.py",
    "playgrad/procedural/partition.py",
    "playgrad/procedural/worker.py",
    "playgrad/levels.py",
    "playgrad/physics.py",
    "playgrad/overlaps.py",
    "reports/procedural-expanded/protocol.md",
)


def provenance():
    return {name: sha(name) for name in SOURCES}


def execute(stage, size):
    from scripts import procedural_controls as suite

    suite.ROOT, suite.OUT = ROOT, OUT
    if stage == "generate":
        import contextlib

        import jax

        from scripts.procedural_draws import run

        with (ROOT / f"{size}-heldout.jsonl").open("w") as output:
            # The draw worker sends JSON lines to sys.__stdout__.
            old = sys.__stdout__
            try:
                sys.__stdout__ = output
                with contextlib.redirect_stdout(sys.stderr):
                    run(
                        argparse.Namespace(
                            size=size,
                            bank=0,
                            count=N,
                            paired=N,
                            mutations=0,
                            original=False,
                        )
                    )
            finally:
                sys.__stdout__ = old
        return {"jax": jax.__version__}
    if stage == "native":
        import jax

        suite.native(size, N)
        return {"jax": jax.__version__}
    if stage == "port":
        import mujoco

        suite.port(size, N)
        return {"mujoco": mujoco.__version__}
    raise ValueError(stage)


def worker(stage, size):
    ROOT.mkdir(exist_ok=True, parents=True)
    initial = provenance()
    utc = datetime.now(UTC)
    start = time.monotonic()
    print(utc.isoformat(), size, stage, "started", flush=True)
    versions = execute(stage, size)
    elapsed = time.monotonic() - start
    if initial != provenance():
        raise RuntimeError("Source files changed during execution")
    path = ROOT / f"{size}-{stage}.json"
    write(
        path,
        {
            "n": N,
            "stage": stage,
            "size": size,
            "started": utc.isoformat(),
            "elapsed_seconds": elapsed,
            "versions": versions,
            "sources": initial,
            "cpus": sorted(os.sched_getaffinity(0)),
        },
    )
    print(size, stage, round(elapsed, 1), "seconds", flush=True)


def launch(stage, sizes):
    env = dict(os.environ, PYTHONPATH="/work", JAX_PLATFORMS="cpu")
    if stage == "native":
        env["PYTHONPATH"] += ":/work/upstream/Kinetix"
    python = ".venv-kinetix/bin/python" if stage != "port" else sys.executable
    for size in sizes:
        subprocess.run([python, __file__, stage, size, "--worker"], check=True, env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("native", "generate", "port"))
    parser.add_argument("sizes", nargs="?", default="sml")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if not args.sizes or set(args.sizes) - set("sml"):
        parser.error("unknown size")
    if args.worker:
        worker(args.stage, args.sizes)
    else:
        launch(args.stage, args.sizes)
