"""Every Kinetix level: does the original do what its file says, and does PlayGrad's version do the same as the original?

Needs no search, training, policy or GPU. The original is measured once per run by reference/level_facts.py, one process per level size (about two minutes).
Run it after any change to a level, the loader, playgrad/levels.py or the pinned Kinetix. Differences that we know and accept are listed below by name.
A new one fails, and so does one that disappears, so the list cannot go stale.
Not covered: contacts and joints under load. Those are compared by the 100 fixed scripts of reference/level_check.py. NablaEngine's own integration needs a GPU.
"""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from playgrad.files import read
from playgrad.levels import Level

ROOT = Path(__file__).parents[1]
LEVELS = sorted(read(ROOT / "locks/inventory.json")["kinetix"])
# Kinetix's loader never reads the saved gravity and always uses 9.81. Its commit "Kinetix v1.0.0" (March 2025) then wrote 9.81 into all files.
# This is what the authors had saved before. PlayGrad plays the shipped files, so its gravity is 9.81 too.
LOST_GRAVITY = {"l/h4_cartpole": -2.2, "l/h5_flappy_bird": -4.4, "l/h7_maze_1": 0, "l/h8_maze_2": 0, "l/h11_obstacle_avoidance": -1.6, "l/h12_platformer_1": -1.8,
                "l/h13_platformer_2": -1.8, "l/h14_simple_thruster": 0, "l/h16_thruster_goal": -4.4, "l/h17_unicycle": -1.2}


@pytest.fixture(scope="session")
def original(tmp_path_factory):
    out = tmp_path_factory.mktemp("facts")
    env = os.environ | dict(PYTHONPATH=f"{ROOT}:{ROOT}/upstream/Kinetix", JAX_PLATFORMS="cpu")
    jobs = [subprocess.Popen([ROOT / ".venv-kinetix/bin/python", "-m", "reference.level_facts", out / f"{s}.npz", *(n for n in LEVELS if n[0] == s)],
                             cwd=ROOT, env=env, stdout=subprocess.DEVNULL) for s in "sml"]
    assert [j.wait() for j in jobs] == [0, 0, 0]
    return read_facts(out)


def read_facts(folder):
    facts, summary = {}, dict(shipped={}, paper={})
    for f in sorted(Path(folder).glob("*.npz")):
        with np.load(f) as d:
            for k in d.files:
                if "|" in k:
                    name, field = k.split("|")
                    facts.setdefault(name, {})[field] = d[k]
            part = json.loads(str(d["summary"]))
        for k in ("shipped", "paper"):
            summary[k] |= part[k]
        summary["ignored"] = part["ignored"]
    return facts, summary


def differences(level, o):
    """Names of everything in which PlayGrad's level differs from what the original did."""
    bad, slots, model = [], level.slots, level.model

    def same(what, ours, theirs, tol=1e-5):
        ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)
        if ours.shape != theirs.shape or (ours.size and np.abs(ours - theirs).max() > tol * max(1, np.abs(theirs).max())):
            bad.append(what)
    both = lambda k: np.concatenate([o[f"polygon.{k}"], o[f"circle.{k}"]])  # noqa: E731
    active = np.flatnonzero(both("active"))
    moving = [i for i in active if both("inverse_mass")[i] > 0]
    same("bodies", [b["id"] for b in level.active], active)
    same("moving bodies", list(slots), moving)
    if bad:
        return bad
    same("roles", [b["role"] for b in level.active], both("role")[active])
    same("gravity", model.opt.gravity[:2], o["gravity"])
    same("time step, frames per decision, length", [level.params["max_timesteps"], model.opt.timestep, level.fixed["frame_skip"]], o["limits"])
    state = level.reset()
    same("start poses", np.reshape(state["q"], (-1, 3)), np.c_[both("position"), both("rotation")][moving])
    same("start speeds", np.reshape(state["v"], (-1, 3)), np.c_[both("velocity"), both("angular_velocity")][moving])
    mass = model.body_mass[[model.body(f"body{i}_2").id for i in moving]]
    inertia = np.array([model.body(f"body{i}_2").inertia[2] for i in moving])
    same("mass", mass * both("inverse_mass")[moving], np.ones(len(moving)))
    same("inertia", inertia * both("inverse_inertia")[moving], np.ones(len(moving)))
    # Which bodies can push each other
    hit = {tuple(sorted((level.shape_ids[a], level.shape_ids[b]))) for a, b in zip(model.pair_geom1, model.pair_geom2)}
    mode = both("collision_mode")
    want = {(i, j) for i in active for j in active if i < j and o["collide"][i, j] and (i in slots or j in slots)
            and (mode[i] == 2 or mode[j] == 2 or (mode[i] and mode[j]))}
    if hit != want:
        bad.append("colliding pairs")
    # Gravity, motors and thrusters: the same poses, speeds and controls, one physics step, without contacts
    dt, ours = float(model.opt.timestep), []
    for q, v, a in zip(o["q"], o["v"], o["a"]):
        force = np.reshape(level.controls(q[moving].ravel(), v[moving].ravel(), a), (-1, 3))
        after = v[moving] + dt * (force / np.c_[mass, mass, inertia] + [*model.opt.gravity[:2], 0])
        ours.append(level.clip(q[moving].ravel(), after.ravel())[1].reshape(-1, 3) - v[moving])  # both games cap the speed
    same("gravity, motor and thruster motion", ours, o["dv"][:, moving], 2e-4)
    # Goal and hazard
    for (i, j, role), q, reward in zip(o["pairs"], o["pair_q"], o["reward"]):
        after = level.step(state | dict(q=q[moving].ravel().tolist(), v=[0.] * len(state["v"])), [0] * 6)
        first = next((int(r) for r in reward if r), 0)
        if after["event"] != first:
            bad.append(f"event {i} on {j} (role {role}): {after['event']}, original {first}")
    return bad


def test_kinetix_loads_what_its_files_say(original):
    facts, summary = original
    assert sorted(facts) == LEVELS and len(LEVELS) == 74
    assert {n: d for n, d in summary["shipped"].items() if d} == {}


def test_kinetix_reads_every_saved_field(original):
    """Each saved value is changed in turn. Kinetix must notice."""
    assert original[1]["ignored"] == ["gravity"]


def test_shipped_files_against_the_papers_version():
    """Everything the authors designed is still in the files, except the gravity of ten levels and a 5 cm move of the left wall."""
    paper = ROOT / "upstream/Kinetix-paper/worlds"
    lost = {}
    for name in LEVELS:
        a, b = (json.loads((p / f"{name}.json").read_text()) for p in (paper, ROOT / "upstream/Kinetix/kinetix/levels"))
        old, new = (x["env_state"].pop("gravity") for x in (a, b))
        if old != new:
            lost[name] = round(old["1"], 4)
            assert old["0"] == 0 and round(new["1"], 4) == -9.81
        for x in (a, b):
            for i in "12":
                x["env_state"]["polygon"][1]["vertices"][i]["0"] = 0
        assert a == b, name
    assert lost == LOST_GRAVITY


@pytest.mark.parametrize("name", LEVELS)
def test_our_level_matches_the_original(original, name):
    assert differences(Level(name), original[0][name]) == []


def test_these_checks_notice_mistakes(original):
    """Break one thing at a time. A test that cannot fail proves nothing."""
    from playgrad.physics import load
    name = "l/h16_thruster_goal"
    facts = original[0][name]

    def broken(change):
        scene = load(name)
        change(scene["env_state"], next(b for b in scene["env_state"]["circle"] if b["inverse_mass"]))
        return " ".join(differences(Level(name, scene=scene), facts))
    assert broken(lambda s, me: None) == ""
    assert "gravity" in broken(lambda s, me: s.update(gravity=[0, -4.4]))
    assert "mass" in broken(lambda s, me: me.update(inverse_mass=me["inverse_mass"] * 1.01))
    assert "thruster motion" in broken(lambda s, me: s["thruster"][0].update(power=s["thruster"][0]["power"] * 1.01))
    assert "thruster motion" in broken(lambda s, me: s["thruster"][0].update(thruster_binding=1 - s["thruster"][0]["thruster_binding"]))
    assert "roles" in broken(lambda s, me: [b.update(role=0) for b in s["polygon"] if b["role"] == 2])
    assert "start poses" in broken(lambda s, me: me["position"].__setitem__(0, me["position"][0] + .01))
