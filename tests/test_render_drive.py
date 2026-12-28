"""Driving geometry, paused Gym correspondence and public RGB regression."""

from hashlib import sha256
from pathlib import Path

from playgrad.files import read
from playgrad.pixels import Renderer
from scripts.render_drive import ACTIONS, SEEDS, TASK, replay
from scripts.render_duel import summary
from scripts.render_metrics import arr, car_paint, gate_stripe, pair, transverse_paint

ROOT = Path("reports/render")


def test_country_drive_correspondence():
    record = read(ROOT / "drive-probes.json")
    states = replay()
    assert record["seeds"] == list(SEEDS)
    assert record["actions"] == list(ACTIONS)
    assert set(states) == set(record["records"]) == set(record["rgb"])
    assert not record["mismatches"]
    for case, state in states.items():
        source = record["records"][case]
        for name in ("x", "y", "angle"):
            assert abs(source[name] - state[name]) <= 1e-8
        assert source["checkpoint"] == state["score"]
    with Renderer() as renderer:
        frames = renderer.frames(TASK, list(states.values()))
        for case, frame in zip(states, frames, strict=True):
            assert sha256(frame.tobytes()).hexdigest() == record["rgb"][case]["training"]


def test_country_drive_cues():
    record = read(ROOT / "drive-probes.json")
    reset = read(ROOT / "landmarks.json")["player"]["3d_drive"]
    scenes = {k: arr(ROOT / k / (TASK + ".png")) for k in ("native", "viewer", "rl", "training")}
    for key, img in scenes.items():
        assert sha256(img.tobytes()).hexdigest() == record["rgb"]["42-0"][key]
    for size, left, right in (("full", "native", "viewer"), ("low", "rl", "training")):
        for detect in (car_paint, gate_stripe, transverse_paint):
            group = record["landmarks"][size + "_" + detect.__name__]
            assert len(group["rows"]) == len(SEEDS) * (len(ACTIONS) + 1) == 64
            assert group["all"] == summary(group["rows"])
            assert group["rows"][0] == pair(
                detect(scenes[left]), detect(scenes[right]), 822, 463, case="42-0"
            )
        car = record["landmarks"][size + "_car_paint"]
        assert car["rows"][0] == {**reset[size], "case": "42-0"}
        assert car["all"]["both"] == 64 and car["all"]["p95"] < 0.01
    legacy = arr(ROOT / "drive-before.png")
    # The old yellow shoulder trips the color-only detector even though the
    # stripe is missing. More warm pixels alone do not certify gate geometry.
    assert gate_stripe(legacy)["pixels"] == 2978
    assert gate_stripe(scenes["viewer"])["pixels"] == 738
    target = transverse_paint(scenes["native"])
    assert pair(target, transverse_paint(legacy), 822, 463)["error"] > 0.1
    assert pair(target, transverse_paint(scenes["viewer"]), 822, 463)["error"] < 0.01
    before = car_paint(legacy)["bounds"]
    after = car_paint(scenes["viewer"])["bounds"]
    original = car_paint(scenes["native"])["bounds"]
    for i in range(4):
        assert abs(after[i] - original[i]) < abs(before[i] - original[i])
