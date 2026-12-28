"""Named CPU PPO recipe verification on the saved source layouts."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad import level_epoch as recipe
from playgrad import mixed, ppo, runtime
from playgrad.files import read, sha

PANEL = Path("reports/level-epochs")
SINGLE = Path("reports/level-epoch-example")
CAR = "kinetix/s/h2_one_wheel_car"


def test_named_contracts():
    report = read(PANEL / "evaluation.json")
    clock = read(PANEL / "terminal.json")
    assert (
        clock["status"] == "completed"
        and clock["elapsed_seconds"] < clock["work_seconds"] <= 540
    )
    assert report["failed"] == {} and len(report["levels"]) == 74
    assert set(report["levels"]) == {runtime.THRUST, *runtime.LEVELS}
    assert report["active_bindings"] == 130 and report["training_decisions"] == 74 * 128
    for task, row in report["levels"].items():
        assert row["updates"] == 8 and row["restored_at"] == 4
        assert row["max_export_error"] <= 1e-4 and row["restored_suffix_identical"]
        assert row["actor_replay_equal"] and row["evaluation_horizon"] == mixed.CAP
        assert sha(PANEL / task / "ckpt/actor_000008.npz") == row["actor_sha256"]
        s = runtime.reset(task)
        snapshot = json.dumps(s)
        controls = recipe.action(PANEL, task, s)
        assert json.dumps(s) == snapshot
        assert len(controls) == 6 and np.isfinite(controls).all()
        for i, value in enumerate(controls):
            assert (-1 if i < 4 else 0) <= value <= 1
            if i not in row["active"]:
                assert value == 0
        nxt = runtime.step(task, s, controls)
        assert nxt["step"] == 1


def test_full_episode_replay_and_binding_guard():
    report = read(SINGLE / "evaluation.json")
    assert (
        report["actor_sha256"]
        == read(PANEL / "evaluation.json")["levels"][CAR]["actor_sha256"]
    )
    assert recipe.replay(SINGLE)["replayed"] == 1
    for mode, update in (("initial", 0), ("trained", 8), ("idle", None)):
        saved = read(SINGLE / (mode + ".json"))
        result, controls, rewards = recipe.episode(
            SINGLE, CAR, report["evaluation_horizon"], update
        )
        assert result["terminated"] != result["truncated"]
        np.testing.assert_allclose(saved["controls"], controls, atol=1e-5)
        np.testing.assert_allclose(saved["rewards"], rewards, atol=1e-5)
    with pytest.raises(ValueError, match="wrong level"):
        recipe.action(SINGLE, runtime.THRUST, runtime.reset(runtime.THRUST))
    with pytest.raises(ValueError, match="reset"):
        recipe.action(SINGLE, CAR, dict(runtime.reset(CAR), terminated=True))


def test_actual_learner_recovery():
    template = {**mixed.initialize(0), "order": jnp.zeros((8, 16), jnp.int32)}
    restored = ppo.restore(SINGLE / "ckpt/full_000004.npz", template, 4)
    expected = ppo.restore(SINGLE / "ckpt/full_000008.npz", template, 8)
    order = np.asarray(restored["order"])
    np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(128))
    with np.load(SINGLE / "minibatches.npz", allow_pickle=False) as z:
        data = jax.device_put({k: z[k] for k in z.files})
    for indices in order[4:]:
        restored, _ = mixed.update(
            restored, jax.tree.map(lambda x, idx=indices: x[idx], data)
        )
    assert mixed.identical(restored, expected)
