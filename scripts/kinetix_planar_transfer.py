"""Repeat the frozen H4 camera check with the optional planar constraints."""

import argparse
from pathlib import Path
from unittest.mock import patch

from playgrad import runtime
from playgrad.files import read, sha, write
from playgrad.planar import PlanarLevel
from scripts.kinetix_rgb_transfer import evaluate


def run(out):
    sources = (
        "scripts/kinetix_planar_transfer.py",
        "playgrad/planar.py",
        "playgrad/planar_kernels.py",
        "playgrad/levels.py",
        "playgrad/runtime.py",
        "reports/kinetix-camera/transfer/result.json",
    )
    inputs = {src: sha(src) for src in sources}
    candidate = PlanarLevel(runtime.THRUST.removeprefix("kinetix/"))

    # Scope both H4 accessors to this standalone diagnostic. The shared
    # evaluator uses thrust() at reset and level(task) at every decision.
    def resolve(task):
        if task != runtime.THRUST:
            raise ValueError(task)
        return candidate

    with (
        patch.object(runtime, "level", resolve),
        patch.object(runtime, "thrust", lambda: candidate),
    ):
        evaluate(out)

    if any(sha(src) != digest for src, digest in inputs.items()):
        raise ValueError("Changed evaluation source")
    report = read(out / "result.json")
    report.update(backend=candidate.backend)
    report["inputs"].update(inputs)
    write(out / "result.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
