"""Frozen checkpoint analysis, terminal masks, uncertainty and disconnected VJP checks."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from nablapo.core.critic import normalize
from nablapo.core.trainer import actor_spec_for
from nablapo.nets import actor, critic

from playgrad.engine import load_case
from playgrad.files import read, sha
from playgrad.gpu_task import load_variants
from scripts import critic_direction as d


def test_resets_and_last_truncation():
    # One physical terminal, a truncation and a live final row, in that order.
    log = {
        "r": np.array([[1.0], [2.0], [3.0], [4.0]]),
        "v2": np.array([[30.0], [40.0], [50.0], [60.0]]),
        "done": np.array([[True], [False], [True], [False]]),
        "term": np.array([[True], [False], [False], [False]]),
    }
    np.testing.assert_allclose(d.components(log, 0.5)[:, 0], [8.5, 42.5, 51.0])
    log["done"][-1] = True
    np.testing.assert_allclose(d.components(log, 0.5)[:, 0], [8.5, 42.5, 51.0])
    log["term"][-1] = True
    np.testing.assert_allclose(d.components(log, 0.5)[:, 0], [8.5, 12.5, 21.0])


def test_matched_steps_do_not_leak_to_another_episode():
    g = np.zeros((3, d.H, d.N))
    g[:, :, :-1] = 1
    mask = np.ones((d.H, d.N), bool)
    mask[3:] = False
    arms = d.interventions(g, mask)
    for name in ("predicted", "random", "opposite"):
        step = arms[name]
        np.testing.assert_allclose(np.linalg.norm(step[:, :-1], axis=0), d.SIZE, atol=1e-7)
        assert not step[3:].any() and not step[:, -1].any()
    np.testing.assert_array_equal(arms["predicted"], -arms["opposite"])


def test_stability_does_not_look_at_ad():
    data = {
        "fd": np.ones((3, 3, 8, 4)),
        "signature": np.zeros((8, 4, 6)),
        "mode_pairs": np.zeros((3, 8, 2, 8, 4, 6)),
    }
    data["fd"][1, 0, 0, 0] = 0.1
    data["mode_pairs"][:, 1, 0, 4, 1, 0] = 1
    data["mode_pairs"][0, 3, 0, 1, 2, 5] = 1
    _, stable, changes = d.stability(data)
    assert not stable[0, 0, 0] and stable[1, 0, 0]
    assert not np.any(stable[:, 1, 1]) and stable[:, 3, 2].all()
    assert changes.sum() == 4


def test_frozen_models_and_disconnected_physics_vjp():
    class Frozen(d.CPU):
        def step(self, s, a):
            return super().step(jax.lax.stop_gradient(s), jax.lax.stop_gradient(a))

    model, scene, reset = load_case("fixtures")
    host = Frozen(model, scene, reset)
    env = d.Control(host, d.traced(load_variants(Path("fixtures"), sha("fixtures/h4.xml"))))
    env.record_decisions = True
    cfg = d.config(d.RUN)
    spec = actor_spec_for(env, cfg, "mlp")
    params = d.restore(d.RUN / "ckpt/full_000256.npz", spec, cfg.learner)
    state = env.batch_reset(jax.random.PRNGKey(2), d.N)
    w = d.window_fn(env, cfg.learner, spec, 3.0)
    (g, stats), log = jax.jit(jax.grad(w, argnums=(4, 5), has_aux=True))(
        params, state, state, jnp.float32(1), jnp.zeros((d.H, d.N)), jnp.zeros(2)
    )
    assert not np.any(g) and not np.any(stats)
    assert log["terms"]["contact"].shape == (d.H, d.N, 2)
    assert np.any(log["r"]) and np.any(log["v2"])
    a, c, n = params
    v = critic.make(cfg.learner.actor.precision, "silu", "none")
    nxt = v(c, normalize(n, log["cobs"], 1e-8))
    np.testing.assert_allclose(nxt, log["v2"], atol=2e-6)
    base = actor.make(spec)[0](a, state.residual, jnp.empty((d.N, 0)))
    np.testing.assert_allclose(base, log["a_pi"][0], atol=2e-6)
    reverse = d.backward(env, cfg.learner, spec, d.window_fn(env, cfg.learner, spec, 0.0))
    saved = reverse(params, state, state, np.zeros((d.H, d.N), np.float32), jnp.zeros(2))
    for key in ("ad", "cot_reward", "cot_clipped"):
        assert not np.any(saved[key])
    np.testing.assert_array_equal(saved["hist"], np.asarray(log["hist"], np.float32))
    np.testing.assert_array_equal(saved["training_signature"], d.signature(jax.device_get(log)))
    np.testing.assert_allclose(saved["training_actor"], log["a_pi"][..., 0], atol=2e-6)


def test_contact_masks_track_both_substeps_without_counting_duplicate_manifolds():
    pairs = jnp.array([[[3, 3, -1], [4, 1, 2]]], dtype=jnp.int32)
    dist = jnp.array([[[0.0, -0.1, 0.0], [-0.2, 0.1, 0.0]]])
    np.testing.assert_array_equal(jax.jit(d.contact_mask)(pairs, dist), [[8, 20]])


def test_saved_evidence():
    folder = Path("reports/critic-direction")
    path = folder / "direction_000256.npz"
    report = read(path.with_suffix(".json"))
    assert report["trace_sha256"] == sha(path)
    assert report["checkpoint_sha256"] == sha(d.RUN / "ckpt/full_000256.npz")
    with np.load(path, allow_pickle=False) as data:
        assert "ad" not in data and "cot_clipped" not in data
        assert data["method"] == "mujoco_fd"
        assert data["hist"].shape == (d.H, d.N, 4)
        np.testing.assert_array_equal(data["training_actor"], data["actor"])
        np.testing.assert_allclose(data["fd"][:, 0] + data["fd"][:, 1], data["fd"][:, 2], atol=1e-7)
        assert d.summary(data)["components_mean"] == pytest.approx(report["components_mean"])
    native = read(folder / "original_000256.json")
    assert native["directions_sha256"] == sha(path)
    assert native["rows_sha256"] == sha(folder / "original_000256.npz")
    assert all(
        row["wins"] + row["hazards"] + row["timeouts"] == d.N for row in native["arms"].values()
    )
