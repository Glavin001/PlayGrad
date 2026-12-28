"""Bounded controls and scoring logic without loading either simulator."""
import numpy as np

from scripts import procedural_controls as suite


def test_prescribed_public_controls():
    a = suite.policies("m", 17)
    assert a.dtype == np.float32
    assert a.shape == (3, 256, 6)
    assert not a[0].any()
    np.testing.assert_array_equal(a, suite.policies("m", 17))
    assert not np.array_equal(a, suite.policies("l", 17))
    assert not np.array_equal(a, suite.policies("m", 18))
    np.testing.assert_array_equal(a[1, 0], a[1, -1])
    np.testing.assert_array_equal(a[1, 0], a[2, 32])
    assert not np.array_equal(a[2, 15], a[2, 16])
    assert (abs(a) <= 1).all() and (a[..., 4:] >= 0).all()


def test_success_uses_hard_event_and_keeps_timeouts(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(suite, "OUT", tmp_path)
    events = np.array([[0, 1, 1], [-1, -1, 1]], dtype=np.int8)
    for label in ("port", "heldout", "oracle"):
        np.savez(tmp_path / f"s-{label}.npz", events=events, steps=np.where(events == 0, 256, 3),
                 rewards=np.ones((2, 3, 256)), hashes=["x", "y"])
        if label == "heldout":
            events[1, 2] = -1
    rows = suite.summarize("s")["policies"]
    assert rows["idle"]["port"]["wins"] == 0
    assert rows["idle"]["port"]["timeouts"] == 1
    assert rows["idle"]["port"]["losses"] == 1
    assert rows["held"]["port"]["new_wins_over_idle"] == 1
    assert rows["alternating"]["paired_event_agreement"] == 1
    assert rows["alternating"]["independent_solve_tv"] == .5
    assert not rows["alternating"]["tv_passed"]
