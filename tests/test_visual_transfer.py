"""Verify the frozen actor, paired scenarios, and the recorded transfer failure."""

from pathlib import Path

import numpy as np
from PIL import Image

from playgrad.files import read, sha
from playgrad.runtime import THRUST, step
from playgrad.visual_loop import Actor
from scripts.visual_transfer import NATIVE, lines, replay_h4, reset_h4

PORT = Path("reports/visual-transfer")


def test_unchanged_actor_and_heldout_scenarios():
    result = read(PORT / "evaluation.json")
    for source, hash_value in result["source_sha256"].items():
        if source.startswith("reports/visual-native/"):
            assert sha(source) == hash_value
    native = lines(NATIVE / "h4-actor.jsonl")
    local = lines(PORT / "h4.jsonl")
    key = lambda row: (row["gap"], row["vx"], row["named"])
    assert list(map(key, native)) == list(map(key, local))
    assert len(local) == 101 and local[0]["named"]
    assert sum(row["event"] == 1 for row in local[1:]) == result["h4"]["successes"]
    assert (
        sum(row["replay"]["event"] == 1 for row in local[1:])
        == result["h4"]["native_replay_wins"]
    )
    player = [
        r["seed"] for r in lines(NATIVE / "gallery.jsonl") if r["kind"] == "actor"
    ]
    port = lines(PORT / "gallery.jsonl")
    assert [r["seed"] for r in port] == player
    assert (
        sum(s["reward"] > 0 for r in port for s in r["steps"])
        == result["gallery"]["hits"]
    )


def test_same_actor_two_views():
    for prefix in (NATIVE, PORT):
        policy = Actor(NATIVE / "actor.npz", "aim")
        if prefix == PORT:
            row = lines(PORT / "gallery.jsonl")[0]
        else:
            row = next(
                r for r in lines(NATIVE / "gallery.jsonl") if r["kind"] == "actor"
            )
        for i, s in enumerate(row["steps"]):
            assert (
                policy(np.asarray(Image.open(prefix / f"gallery-{i}.png")))
                == s["action"]
            )
    for key, entry in read(PORT / "frames.json").items():
        assert sha(NATIVE / f"{key}.png") == entry["original_sha256"]
        assert sha(PORT / f"{key}.png") == entry["port_sha256"]


def test_reproduce_h4_gap():
    failure = read(PORT / "failure.json")
    i = failure["index"]
    assert failure["verified_native_episodes"] == 101
    native = lines(NATIVE / "h4-actor.jsonl")[i]
    local = lines(PORT / "h4.jsonl")[i]
    assert replay_h4(native)["event"] == 1
    state = reset_h4(local)
    for value in local["actions"]:
        state = step(THRUST, state, [0, 0, 0, 0, value, 0])
    assert state["truncated"] and state["event"] == 0
    for label, row in (("native", native), ("port", local)):
        policy = Actor(NATIVE / "actor.npz", "h4")
        image = np.asarray(Image.open(PORT / f"{label}-case-0.png"))
        assert np.isclose(policy(image)[4], row["actions"][0], atol=1e-6)
