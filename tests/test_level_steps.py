"""All 74 levels, one decision at a time against original Kinetix: same sight, same endings, same pay. CPU, no training. See reference/level_steps.py."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from playgrad.files import read

ROOT = Path(__file__).parents[1]
LEVELS = sorted(read(ROOT / "locks/inventory.json")["kinetix"])
USUAL = json.loads((ROOT / "tests/level_steps.json").read_text())
PARTS = [LEVELS[i::4] for i in range(4)]


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    out = tmp_path_factory.mktemp("steps")
    env = os.environ | dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1")
    play = [subprocess.Popen([ROOT / ".venv-kinetix/bin/python", "-m", "reference.level_steps", "play", out / f"{i}.npz", *names], cwd=ROOT,
                             env=env | dict(PYTHONPATH=f"{ROOT}:{ROOT}/upstream/Kinetix"), stderr=subprocess.DEVNULL) for i, names in enumerate(PARTS)]
    assert [p.wait() for p in play] == [0] * 4
    ours = [subprocess.Popen([ROOT / ".venv/bin/python", "-m", "reference.level_steps", "compare", out / f"{i}.npz"], cwd=ROOT,
                             env=env | dict(PYTHONPATH=str(ROOT)), stdout=subprocess.PIPE, text=True) for i in range(4)]
    found = {}
    for p in ours:
        for line in p.communicate()[0].splitlines():
            x = line.split()
            found[x[0]] = float(x[2]), int(x[5].split("/")[0]), float(x[7]), float(x[9]), float(x[11])
        assert p.returncode == 0
    return found


@pytest.mark.parametrize("name", LEVELS)
def test_same_as_the_original(rows, name):
    seen, endings, pay, speed, drift = rows[name]
    assert seen < 1e-5, "the policy sees something else"
    assert endings <= 1, "decisions end differently"  # a touch that one of the two games just misses
    assert pay < 1e-5, "decisions are paid differently"
    # Contacts and joints are soft in ours, so every level has its own usual difference, measured on 2026-12-29. A larger one is a change of ours or of the original
    assert speed < 1.25 * USUAL[name] + .02, "bodies move differently"
    # KNOWN DEFECT: the goal ball of this level starts .007 inside a wall. Kinetix tolerates that, MuJoCo pushes it out and it rolls away. Do not train on it
    # Next largest: .104 in s/h9_explode_then_thrust_over, whose bodies start deep inside each other
    assert (drift < .12) == (name != "l/car_swing_around"), "a goal or hazard drifts away by itself"
