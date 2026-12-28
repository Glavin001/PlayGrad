"""Bridge tests. Run `python tests/test_planar_bridge.py` for both 22-lane CPU VJP preflights."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from nablapo.tasks.bench.env import BenchEnv

from playgrad.planar_bridge import SCENES, build, gradients, resolved_planar
from scripts.official_nabla import recipe

SOURCES = dict(zip(SCENES, ("transfer-wheel-001", "transfer-arm-001"), strict=True))


def archived(name):
    paths = sorted((Path("reports/official/results") / SOURCES[name]).glob("*/native.npz"))
    assert len(paths) == 22
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            yield data["actions"][:8], data["observations"][0], data["rewards"][:8]


@pytest.mark.parametrize("name", SCENES)
def test_settings_reset_and_impulse_state(name):
    base, protocol = recipe("cheetah-run")
    config, actual = resolved_planar(name)
    assert actual == protocol and base.config.learner == config.config.learner
    assert {k for k in base.values if base.values[k] != config.values[k]} == {
        "task.family",
        "task.env",
    }
    env = build(name, cpu=True)
    engine = env.task.bridge.engine
    assert env.applied.__func__ is BenchEnv.applied
    assert env.task.bridge.live_state and env.task.bridge.manifolds
    model = engine.level.model
    assert model.npair == model.neq == model.ntendon == 0
    actions, observation, _ = next(archived(name))
    initial = env.batch_reset(jax.random.PRNGKey(0), 2)
    np.testing.assert_allclose(env.critic_obs(initial)[0], observation, atol=1e-6)
    # Populate both caches to expose loss of hidden state at a compact/restore boundary.
    scene = initial.ts.aux["scene"]
    for key in ("joint_impulses", "contact_impulses"):
        scene[key] = jnp.ones_like(scene[key])
    restored = env.restore(env.compact(initial))
    unpacked = env.task.unpack(restored.ts)
    np.testing.assert_array_equal(unpacked.scene.joint_impulses, 1)
    np.testing.assert_array_equal(unpacked.scene.contact_impulses, 1)
    # A goal at the last decision is a termination, never also a timeout.
    restored.ts.aux["scene"]["event"] = jnp.array([1, 0])
    ended = restored._replace(ts=restored.ts._replace(t=jnp.array([256, 256])))
    np.testing.assert_array_equal(env.terminated(ended), [True, False])
    np.testing.assert_array_equal(env.truncated(ended), [False, True])
    np.testing.assert_array_equal(env.reward(ended, ended, actions[:2])[0], 0)
    after = jax.eval_shape(env.batch_step, ended, actions[:2])
    assert jax.tree.structure(after) == jax.tree.structure(ended)
    for key in ("joint_impulses", "contact_impulses"):
        assert after.ts.aux["scene"][key].shape == scene[key].shape


def test_only_normalized_trajectories_and_supported_tasks():
    with pytest.raises(ValueError, match="archived"):
        resolved_planar("m/arm_hard")
    for a in (
        np.zeros((0, 8, 6)),
        np.zeros((1, 7, 6)),
        np.full((2, 8, 6), np.nan),
        np.ones((1, 8, 6)) * 1.01,
    ):
        with pytest.raises(ValueError, match="normalized"):
            gradients(None, a)


def preflight(name):
    env = build(name, cpu=True)
    actions, _, rewards = map(np.stack, zip(*archived(name), strict=True))
    report = gradients(env.task.bridge.engine, actions)
    assert report["backend"] == "cpu_free_step_numerical_diagnostic"
    assert report["finite"] and report["disconnected_peak"] == 0
    assert np.shape(report["score_vjp"]) == (22, 8, 6)
    assert report["live_decisions"] == [8] * 22
    assert len(report["rows"]) == 22 * (len(report["active"]) + 1) * 3
    for row in report["rows"]:
        if not row["active"]:
            assert not row["contact_switches"] and not row["event_or_mask_switches"]
            assert all(
                row[key]["centered"] == row[key]["reverse"] == 0 for key in ("velocity", "score")
            )
    # The first deployment row is smooth and inside the physical motor range.
    probe = next(
        r for r in report["rows"] if r["binding"] == 0 and r["lane"] == 0 and r["epsilon"] == 0.003
    )
    assert not probe["contact_switches"] and not probe["crosses_control_clamp"]
    for key in ("velocity", "score"):
        np.testing.assert_allclose(
            probe[key]["reverse"], probe[key]["centered"], rtol=0.01, atol=2e-5
        )
    assert max(report["base_max_difference"].values()) < 1e-5
    print(
        name,
        "native reference max 8-decision score difference",
        float(np.max(abs(rewards.sum(-1) - report["base"]["score"]))),
        "diagnostic JSON bytes",
        len(json.dumps(report, allow_nan=False)),
        flush=True,
    )


if __name__ == "__main__":
    for scene in SCENES:
        preflight(scene)
