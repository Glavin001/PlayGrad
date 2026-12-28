"""GymEnv lifecycle regressions. No browser needed to replay the pinned state projections."""

import json

import pytest

from playgrad import runtime
from playgrad.files import read, sha
from playgrad.player_episode import Episode
from reference.player_inputs import LEFT, RIGHT, absolute, cmd
from scripts.player_inputs import ROOT, check_all, load


@pytest.mark.parametrize("root,n,errors", [(ROOT, 360, 112), (ROOT / "boundaries", 33, 6)])
def test_gymenv_commands(root, n, errors):
    report = check_all(root)
    assert report == read(root / "comparison.json")
    assert report["commands"] == report["accepted"] == n
    assert report["invalid_commands"] == errors
    assert report["validation_differences"] == report["failed_rows"] == 0
    # The Python port has no Playwright dependency. Record JavaScript errors
    # surfaced as Playwright Error separately from changed accept/reject behavior.
    assert report["exception_type_differences"] == (0 if root == ROOT else 6)
    for case in report["traces"].values():
        for mismatch in case["error_types"]:
            assert (mismatch["original"], mismatch["local"]) == ("Error", "RuntimeError")
            assert mismatch["command"]["mouse"]["mode"] == "relative"
    assert report["trace_sha256"] == sha(root / "trace.json.gz")
    if root == ROOT:
        ids = {k.split("/")[0] for k in report["traces"]}
        assert ids == {t.split("/")[1] for t in runtime.TASKS if t.startswith("player1/")}


def test_crafting_drag_releases_before_new_move_and_forks():
    env = Episode(runtime.CRAFT)
    initial = env.reset()
    first, second = load()["traces"]["base_2d_ui_crafting/absolute/854"]["actions"][:2]
    env.step(first)
    moving = env.step(second)
    assert moving["inventory"] == initial["inventory"]
    snapshot = json.dumps(moving)
    branch = Episode(runtime.CRAFT)
    branch.state = json.loads(snapshot)
    released = env.step(cmd(ms=1, mouse=absolute(1, 1)))
    assert released["ticks"] == 3 and released["invalid"] == 0
    assert released["inventory"][0] == initial["inventory"][27]
    assert released["inventory"][27] is None
    assert released["pointer"] != moving["pointer"]
    assert branch.step(cmd("wait", 1))["inventory"] == released["inventory"]
    assert json.dumps(moving) == snapshot


def test_hold_to_charge_then_release_on_first_omission():
    env = Episode("player1/base_3d_duel")
    env.reset()
    assert env.step(cmd(mouse_hold=LEFT))["charge"] == pytest.approx(0.2)
    assert env.step(cmd(mouse_hold=LEFT))["charge"] == pytest.approx(0.4)
    state = env.step(cmd("wait", 1))
    assert state["ticks"] == 25 and state["charge"] == 0 and not state["held"]


@pytest.mark.parametrize("task", [runtime.AIM, runtime.AIM2D])
def test_button_aliases_and_validation_are_atomic(task):
    env = Episode(task)
    env.reset()
    assert env.step(cmd(mouse_click=RIGHT))["shots"] == 0
    assert env.step(cmd("mouse_left", 1))["shots"] == 1
    assert env.step(cmd("wait", 1, mouse_click=LEFT))["shots"] == 1
    old = json.dumps(env.state)
    for invalid in (absolute(-1, 0), absolute(0, float("nan")), absolute(1001, 10)):
        with pytest.raises(RuntimeError):
            env.step(cmd(mouse=invalid))
        assert json.dumps(env.state) == old and env.count == 3


def test_keys_and_taps_only_apply_during_the_current_decision():
    task = "player1/base_2d_arcade_planar"
    a, b = Episode(task), Episode(task)
    a.reset()
    b.reset()
    assert a.step(cmd(ms=50, key_hold={"KeyD": True, "w": False}, key_tap="ArrowDown")) == b.step(
        cmd(ms=50, keys="d+s")
    )
    stopped = a.step(cmd("wait", 20))
    assert stopped["player"] == b.state["player"]


def test_relative_selection_persists_until_next_absolute_motion():
    env = Episode(runtime.AIM)
    env.reset()
    env.step(cmd(ms=1, mouse=absolute(260, 180)))
    env.step(cmd("move_pointer", 1, dx=1, dy=1))
    # Virtual holds in 3D aim fire on every command. A physical hold in
    # absolute mode issues one mousedown and persists until omission.
    for shots in (1, 2):
        assert env.step(cmd(ms=1, mouse_hold=LEFT))["shots"] == shots
    env.step(cmd(ms=1, mouse=absolute(260, 180), mouse_hold=LEFT))
    assert env.step(cmd(ms=1, mouse_hold=LEFT))["shots"] == 3
