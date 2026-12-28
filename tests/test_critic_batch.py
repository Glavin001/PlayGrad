"""Replay sampler and clipping checks without a CUDA library or a second simulator."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from nablapo.core.trainer import actor_spec_for

from playgrad.engine import load_case
from playgrad.files import read, sha
from playgrad.gpu_task import ThrustControl, load_variants
from scripts import critic_batch as b

TASK = Path("reports/modal/critic-replay-001/task")
CPU = Path("reports/critic-direction/batch-cpu")
FIXTURES = Path("fixtures")


def test_reset_keys_indices_and_exploration():
    tape = b.read_tape(TASK)
    cfg = b.config(TASK)
    n = len(read(FIXTURES / "variants.json"))
    _, _, details = b.verify_rng(tape, cfg, n)
    assert details["keys"] == 144 and details["resets"] == 226
    assert details["decisions"] == 36864 and details["max_abs_raw"] < 2e-6
    tape["key"][-1, 0] ^= np.uint32(1)
    with pytest.raises(AssertionError):
        b.verify_rng(tape, cfg, n)


def test_cpu_preflight():
    report = read(CPU / "summary.json")
    assert report["backend"] == "mujoco_cpu" and not report["bitwise"]
    assert report["windows_sha256"] == sha(TASK / "windows.npz")
    assert report["batch_sha256"] == sha(CPU / "batch.npz")
    assert [r["update"] for r in report["rows"]] == list(b.UPDATES)
    for r in report["rows"]:
        assert r["checkpoint_sha256"] == sha(TASK / f"ckpt/full_{r['update'] - 1:06d}.npz")
        assert all(
            r["different"][k] == 0 for k in ("index", "term_age", "term", "done", "term_event")
        )
    with np.load(CPU / "batch.npz", allow_pickle=False) as arrays:
        assert set(arrays) == {"update", "hist", "a_pi", "key"}
        assert arrays["a_pi"].shape == (16, 8, 32, 1)
        assert arrays["hist"].shape == (16, 8, 32, 4)
        np.testing.assert_array_equal(arrays["update"], b.UPDATES)


def test_disconnected_reverse_and_readout():
    class Frozen(b.CPU):
        def step(self, s, a):
            return super().step(jax.lax.stop_gradient(s), jax.lax.stop_gradient(a))

    cfg = b.config(TASK)
    env = ThrustControl(
        Frozen(*load_case(FIXTURES)), b.traced(load_variants(FIXTURES, sha(FIXTURES / "h4.xml")))
    )
    env.record_decisions = True
    spec = actor_spec_for(env, cfg, "mlp")
    params = b.restore(TASK / "ckpt/full_000128.npz", spec, cfg.learner)
    fn = b.batch_window(env, cfg.learner, spec, True)
    state = env.batch_reset(jax.random.PRNGKey(42), b.N)
    args = params, state, state, jax.random.PRNGKey(43)
    full, a = fn(*args, True)
    zeroed, z = fn(*args, False)
    assert not np.isclose(float(full), float(zeroed))
    assert np.any(a["v2"]) and not np.any(z["v2"])
    assert not np.any(a["grad_a"]) and not np.any(z["grad_a"])
    assert a["grad_a"].shape == (8, 32, 1)
    for k in a.keys() - {"v2"}:
        np.testing.assert_array_equal(a[k], z[k])
    fixed = -jnp.mean(jnp.sum(z["r"] * 0.99 ** jnp.arange(b.H)[:, None], axis=0))
    np.testing.assert_allclose(fixed, zeroed, atol=1e-6)


def test_signed_gradient_comparison():
    g = np.array([0.25, -0.125])
    r = b.verify_batch({"grad_a": g}, {"grad_a": -g})
    assert r["grad_a_relative_l2"] == 2 and r["grad_a_sign_changes"] == 2
    assert r["grad_a_signed_dot"] < 0
