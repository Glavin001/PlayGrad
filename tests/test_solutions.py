"""Every level that has a hand-written controller in solutions/ can be won, in original Kinetix and in PlayGrad's version, also after small changes.

A controller reacts to the state, so it keeps working when a level or the physics changes a little. That makes it a proof that the level can be completed.
No controller for a level means that nobody has written a good one yet. It does not mean that the level is impossible. solutions/run.py has the rules.
Levels whose goal is out of reach are tested as balancing: last to the end. Their result says "aim": "balance".
"""
import json
import os
from pathlib import Path
import re
import subprocess

import pytest

from playgrad.files import read
from solutions.run import controller, play

ROOT = Path(__file__).parents[1]
DONE = [n for n in sorted(read(ROOT / "locks/inventory.json")["kinetix"]) if (ROOT / f"solutions/{n.replace('/', '_')}.py").exists()]


@pytest.fixture(scope="session")
def original():
    env = os.environ | dict(PYTHONPATH=f"{ROOT}:{ROOT}/upstream/Kinetix", JAX_PLATFORMS="cpu")
    jobs = [subprocess.Popen([ROOT / ".venv-kinetix/bin/python", "-m", "solutions.run", *names], cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
            for s in "sml" if (names := [n for n in DONE if n[0] == s])]
    rows = [json.loads(line) for j in jobs for line in j.communicate()[0].splitlines()]
    return {r["level"]: r for r in rows}


@pytest.mark.parametrize("name", DONE)
def test_original_can_be_won(original, name):
    assert original[name]["ok"], original[name]


@pytest.mark.parametrize("name", DONE)
def test_our_version_can_be_won(name):
    result = play(name, ours=True)
    assert result["ok"], result


@pytest.mark.parametrize("name", DONE)
def test_controller_only_reacts(name):
    """No recorded command lists, and no way around the game."""
    text = (ROOT / f"solutions/{name.replace('/', '_')}.py").read_text()
    assert controller(name).WINS >= .5
    used = {x for x in re.findall(r"^\s*(?:import|from) (\S+)", text, re.M) if not re.fullmatch(r"solutions\.[sml]_\w+", x)}  # or another controller
    assert used <= {"numpy", "math"}
    assert not re.search(r"\b(open|exec|eval|globals|__import__|load|__\w+__)\s*\(", text)
    assert not re.search(r"(?:-?\d*\.?\d+\s*,\s*){25}", text), "looks like a recorded list"
