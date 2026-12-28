"""Bounded, in-sample Kinetix interface exercise with the original training CLI."""

import sys
from pathlib import Path

from nablapo.cli.train import main as train
from nablapo.config import resolve

from playgrad.official_bridge_task import FAMILY, SCENE, register
from scripts.official_nabla import CONFIG, ROOT, recipe

OVERRIDES = (f"task.family={FAMILY}", f'task.env="{SCENE}"', "run.updates=1")


def configs():
    base, _ = recipe("cheetah-run")
    register()
    smoke = resolve(ROOT / CONFIG, OVERRIDES)
    a, b = base.values, smoke.values
    changes = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
    if a.keys() != b.keys() or set(changes) != {
        "task.family",
        "task.env",
        "run.updates",
    }:
        raise ValueError(f"Unexpected configuration changes {changes}")
    if base.config.learner != smoke.config.learner or smoke.config.run.updates != 1:
        raise ValueError("Probe no longer uses the pinned learner and single update")
    return base, smoke, changes


def run(out):
    configs()
    if out.exists():
        raise FileExistsError(out)
    train([str(ROOT / CONFIG), "--out", str(out), "--set", *OVERRIDES])
    if (out / "DONE").read_text() != "1":
        raise RuntimeError("Expected one completed update")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
