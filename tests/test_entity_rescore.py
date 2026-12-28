"""Check the archived and corrected development results without retraining."""

from pathlib import Path

from playgrad.files import read, sha
from scripts.entity_rescore import compare

RUN = Path("reports/entity-epoch")


def test_same_actor_and_training_rollout():
    corrected = read(RUN / "corrected.json")
    assert corrected["training_sha256"] == sha(RUN / "evaluation.json")
    assert corrected["original_sha256"] == sha(RUN / "original.json")
    assert corrected["frozen_sha256"] == sha(RUN / "ckpt/actor_000008.npz")
    train = read(RUN / "evaluation.json")
    replay = corrected["training"]
    assert replay["decisions"] == train["decisions"] == 480
    assert [r["seed"] for r in replay["scenes"]] == [
        r["seed"] for r in train["training_scenes"]
    ]
    assert replay["initial_mean_error"] == 0
    assert {
        "obs",
        "next_obs",
        "mask",
        "native",
        "reward",
        "event",
        "contacts",
        "terminated",
        "truncated",
    } <= set(replay["exact_fields"])


def test_changed_outcomes_and_remaining_solver_gap():
    corrected = read(RUN / "corrected.json")
    native = read(RUN / "original.json")
    agreement = compare(corrected["development"], native)
    assert agreement == corrected["agreement"]
    assert sum(r["matching_events_before"] for r in agreement.values()) == 29
    assert sum(r["matching_events_after"] for r in agreement.values()) == 35
    assert sum(r["matching_event_and_step_after"] for r in agreement.values()) == 27
    for entry in agreement.values():
        changed = [r for r in entry["differences"] if r["changed"]]
        assert {r["seed"] for r in changed} == {84416082, 101193297}
        assert all(r["after_event"] == r["original_event"] == -1 for r in changed)
