"""Verify the public observation path through the real local viewer renderer."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest

from playgrad import runtime
from playgrad.pixels import Renderer
from scripts.pixels import PILOTS, collect, sample


@pytest.fixture(scope="module")
def renderer():
    with Renderer() as current:
        yield current


def test_inventory(renderer):
    tasks = (*runtime.TASKS, *runtime.LEVELS)
    assert len(tasks) == len(set(tasks)) == 90
    pid = renderer.proc.pid
    for task in tasks:
        s = runtime.reset(task)
        if task in runtime.LEVELS or task == runtime.THRUST:
            action = [0] * 6
        elif task in (runtime.AIM, runtime.AIM2D):
            action = [8, 5, 1]
        elif task == runtime.CRAFT:
            action = {"kind": "book_toggle"}
        else:
            action = {"key_hold": ["w", "d"]}
        rgb = renderer.frames(task, [s, runtime.step(task, s, action)])
        assert rgb.dtype == np.uint8 and rgb.shape == (2, 96, 96, 3)
        assert all(np.ptp(frame) > 30 for frame in rgb), task
    assert renderer.proc.pid == pid


@pytest.mark.parametrize("task", PILOTS)
def test_metrics_and_labels_never_drawn(renderer, task):
    s = runtime.reset(task)
    changed = deepcopy(s)
    changed.update(score=-100, hits=82, shots=43, reward=900, rng=200, round=100)
    a, b = renderer.frames(task, [s, changed])
    np.testing.assert_array_equal(a, b)


def test_debug_overlays_excluded(renderer):
    task = "player1/base_3d_duel"
    original = runtime.reset(task)
    alternate = deepcopy(original)
    # The original duel has a visible charge meter and attack animations.
    # Only labels and internal counters must remain absent on the RGB path.
    alternate["enemies"][0].update(health=1, hits=30, attacks=37)
    alternate.update(score=33, hits=34, kills=22, damage_taken=11)
    a, b = renderer.frames(task, [original, alternate])
    np.testing.assert_array_equal(a, b)


def test_book_request_has_no_answer_highlight(renderer):
    task = runtime.CRAFT
    s = runtime.step(task, runtime.reset(task), {"kind": "book_toggle"})
    other = deepcopy(s)
    other["request"] = next(i for i in s["book"] if i != s["request"])
    a, b = renderer.frames(task, [s, other], book=True)
    assert not np.array_equal(a[:16], b[:16])
    np.testing.assert_array_equal(a[16:], b[16:])
    same = renderer.frame(task, s, book=True)
    np.testing.assert_array_equal(a, same)
    with pytest.raises(ValueError):
        renderer.frame(task, runtime.reset(task), book=True)


def test_trajectory_is_step_aligned(renderer):
    task = runtime.AIM2D
    s = runtime.reset(task)
    actions = [[20, 11, 0], [-5, -3, 0]]
    first, last = renderer.trajectory(task, s, actions)
    np.testing.assert_array_equal(first[0], renderer.frame(task, s))
    np.testing.assert_array_equal(first[2], last[0])
    assert not np.array_equal(first[0], last[0])
    assert [first[1], last[1]] == actions
    np.testing.assert_array_equal(
        last[2], renderer.frame(task, runtime.replay(task, s, actions)[-1])
    )


def test_disjoint_samples_and_roundtrip(tmp_path):
    manifest = collect(tmp_path, [2, 1, 1], seed_offset=123000)
    with np.load(tmp_path / "frames.npz", allow_pickle=False) as data:
        assert data.files == ["rgb"]
        frames = data["rgb"]
    labels = [
        json.loads(line)
        for line in (tmp_path / "labels.jsonl").read_text().splitlines()
    ]
    assert len(labels) == len(frames) == 16
    assert len({row["rgb_sha256"] for row in labels}) == 16
    assert {row["split"] for row in labels} == {"train", "adapt", "test"}
    assert all(group["train"]["rows"] == 2 for group in manifest["stats"].values())
    for rgb, row in zip(frames, labels):
        assert row["rgb_sha256"] == hashlib.sha256(rgb).hexdigest()
        task = row["task"]
        state, label = sample(task, row["seed"])
        assert row["action"] == label["action"]
        if task == runtime.CRAFT:
            state = runtime.step(
                task, state, {"kind": "book_entry", "index": row["action"]}
            )
            assert state["output"]["item"] == state["request"]
        elif task != runtime.THRUST:
            assert runtime.step(task, state, row["action"])["hits"] == 1
