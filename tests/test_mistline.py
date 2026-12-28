"""Offline checks. Browser verification is available in scripts.mistline_audit."""

import json

import pytest

from scripts import mistline
from scripts.mistline_audit import evidence


def test_frozen_native_evidence():
    logs = evidence()
    assert set(logs) == {"actor", "initial", "stale"}
    audit = json.loads((mistline.OUT / "audit.json").read_text())
    assert audit["equal_frame_action_reward_steps"] == 2400
    assert audit["demo_undo_passed"]
    assert audit["control_fixture"]["seed"] not in mistline.check()["evaluation_seeds"]
    assert audit["control_fixture"]["signals"] == 8
    assert [
        mistline.digest(mistline.OUT / f"frame-{i}.png") for i in range(8)
    ] == audit["demo_png_sha256"]


def test_actor_payload(tmp_path):
    mistline.unpack(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {
        "actor.npz",
        "initial.npz",
        "visual_loop.py",
    }
    for file in tmp_path.iterdir():
        assert mistline.digest(file) == mistline.digest(mistline.PARENT / file.name)


def test_lock_fails_closed(monkeypatch):
    monkeypatch.setattr(mistline, "GOAL", 1)
    with pytest.raises(ValueError, match="locked"):
        mistline.check()
