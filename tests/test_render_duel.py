"""Check the public observation against independent GymEnv and browser captures."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from playgrad.files import read
from playgrad.pixels import Renderer
from scripts.render_duel import ACTIONS, CHECK, DEV, TASK, charge_bar, checks, replay, summary
from scripts.render_metrics import arr

ROOT = Path("reports/render")


def test_state_timing_and_charge_match_native_gym():
    report = read(ROOT / "duel-probes.json")
    states = replay(DEV + CHECK)
    assert report["actions"] == list(ACTIONS)
    assert set(report["records"]) == set(states) == set(report["rgb"])
    assert not report["mismatches"] and not report["bar_errors"]
    for case, state in states.items():
        source = report["records"][case]
        assert not checks(source, state)
        assert set(report["bar"][case].values()) == {source["ms"] / 4}
    assert {s["charge"] for s in report["records"].values()} == {
        "ready",
        "charging",
        "charged",
        "thrust",
        "recovery",
    }
    assert charge_bar(np.full((96, 96, 3), 255, np.uint8)) is None


def test_rgb_inputs_and_thrust_progress():
    report = read(ROOT / "duel-probes.json")
    states = replay(DEV + CHECK)
    with Renderer() as renderer:
        frames = renderer.frames(TASK, list(states.values()))
        for case, frame in zip(states, frames, strict=True):
            assert sha256(frame.tobytes()).hexdigest() == report["rgb"][case]["training"]
            assert charge_bar(frame) == report["bar"][case]["training"]
        # A thrust must progress even when the label and all world poses stay fixed.
        start = states["42-3"]
        assert start["attack_state"] == "thrust"
        frames = renderer.frames(TASK, [dict(start, phase=t) for t in (0.12, 0.06, 0)])
        assert len({frame[68:].tobytes() for frame in frames}) == 3


def test_detections_include_clipped_and_missing_opponents():
    before = read(ROOT / "duel-before.json")
    report = read(ROOT / "duel-probes.json")
    reset = read(ROOT / "landmarks.json")["player"]["3d_duel"]
    for case, hashes in before["rgb"].items():
        for key in ("native", "rl"):
            assert hashes[key] == report["rgb"][case][key]
    for key, digest in report["rgb"]["42-0"].items():
        assert sha256(arr(ROOT / key / (TASK + ".png")).tobytes()).hexdigest() == digest
    for name, data in report["landmarks"].items():
        assert len(data["rows"]) == 48
        assert data["all"] == summary(data["rows"])
        assert data["development"] == summary(data["rows"][:24])
        assert data["check"] == summary(data["rows"][24:])
    for size in ("full", "low"):
        helmet = report["landmarks"][size + "_helmet"]
        assert helmet["rows"][0] == {**reset[size], "case": "42-0"}
        assert not helmet["all"]["disagreements"]
        assert helmet["all"]["both"] == 47
        cuff = report["landmarks"][size + "_cuff"]
        assert cuff["all"]["both"] == 48 and cuff["all"]["p95"] < 0.01
        assert cuff["development"]["p95"] < before["landmarks"][size + "_cuff"]["all"]["p95"]
