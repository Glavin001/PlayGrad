"""Original PPO evidence, including all previously unobserved checkpoints."""

from typing import NamedTuple

import numpy as np
import pytest

from playgrad.files import read
from reference.kinetix_ppo_state import record, restore
from scripts.kinetix_ppo_dense import RELEASE, audit


class Train(NamedTuple):
    step: int
    params: dict


class Runner(NamedTuple):
    update_step: int
    train_state: Train
    rng: np.ndarray


def test_state_restore_is_numeric_and_checks_template(tmp_path):
    state = Runner(0, Train(0, {"weights": np.array([1.0, 2.0], np.float32)}), np.uint32([42, 7]))
    record(state, tmp_path, 0)
    restored = restore(state, tmp_path, 0)
    np.testing.assert_array_equal(restored.rng, state.rng)
    np.testing.assert_array_equal(restored.train_state.params["weights"], [1.0, 2.0])
    with pytest.raises(ValueError, match="Incompatible"):
        restore(state._replace(rng=np.zeros(1, np.uint32)), tmp_path, 0)
    with pytest.raises(ValueError, match="cadence"):
        record(state, tmp_path, 1)


def test_original_ppo_all_policies_and_counters():
    result = audit(RELEASE, full=False)
    assert result == read(RELEASE / "audit.json")
    assert result["policy_count"] == result["roundtrips"] == 33
    assert result["decisions"] == 65536 and result["optimizer_steps"] == 1024
    assert result["attempts"] == 660
    assert [r["update"] for r in result["matches"]] == [0, 1, 8, 16, 24, 32]
    assert all(r["same_weights"] and r["same_scores"] for r in result["matches"])
    assert result["identical_training_metrics"] == list(range(1, 33))
