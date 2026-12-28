"""Light CPU checks of the actual staged transport without loading a CUDA driver."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from playgrad.engine import batch_reset
from playgrad.files import read
from scripts import boundary_replay as replay
from scripts.boundary_compile import build_model
from scripts.boundary_plan import JOB
from scripts.transfer_drift import DEST, predict


def test_compiled_lane_masks_and_contact_reduction():
    level = build_model("free")

    class TraceFixture:
        # Exercise the trace interface and static shapes only.
        def reset(self, n):
            return batch_reset(level.reset(), n)

        def trace_step(self, current, commands):
            pairs = jnp.array([[[1, -1], [1, 2]], [[4, -1], [-1, -1]]])
            dist = jnp.array([[[-1, 0], [0.1, 0]], [[0, 0], [0, 0]]])
            changed = current._replace(q=current.q + commands[:, :1], event=current.event + 1)
            return changed, (None, None, pairs, dist)

    advance = replay.compiled_advance(TraceFixture(), 2)
    actions = np.ones((2, 6), np.float32)
    first = advance(actions, np.array([True, True]))
    second = advance(actions, np.array([False, True]))
    np.testing.assert_array_equal(first[-1], [2, 1])
    np.testing.assert_array_equal(second[3], [1, 2])
    np.testing.assert_array_equal(first[0][0], second[0][0])
    np.testing.assert_array_equal(first[0][1] + 1, second[0][1])


def test_numpy_actor_and_unequal_open_closed_stopping():
    level = build_model("free")
    bench = Path("reports/modal") / JOB / "bench"
    policy = read(bench / "policy_spec.json")
    u = 4880
    path = bench / f"ckpt/actor_{u:06d}.npz"
    with pytest.raises(ValueError, match="wrong deployment checkpoint"):
        replay.load_actor(path, policy, 0)
    actor = replay.load_actor(path, policy, u)
    with np.load(DEST / JOB / f"{u:06d}.npz") as archive:
        actions, observations = archive["original_actions"], archive["original_observations"]
    np.testing.assert_array_equal(np.stack([predict(actor, o) for o in observations]), actions)
    frames = replay.paired(
        level, [(actor, {"actions": actions[:3]})], replay.local_stepper(level, 2)[0]
    )
    fixed, feedback = frames
    np.testing.assert_array_equal(fixed["actions"], actions[:3])
    assert len(fixed["q"]) == 4 and not fixed["events"].any()
    assert len(feedback["q"]) == len(feedback["actions"]) + 1
    assert feedback["events"][-1] == -1 and not feedback["events"][:-1].any()
    assert len(feedback["actions"]) > 3
    np.testing.assert_allclose(feedback["scores"], np.cumsum(feedback["rewards"]))
