"""PPO plumbing tests with a training double and CPU-only MuJoCo checkpoint replay."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from nablapo.tasks.api import Built, SamplerSpace

from playgrad import ppo
from playgrad.files import read, sha
from playgrad.gpu_task import Config, ThrustControl, ThrustTask, load_variants
from playgrad.inference import load
from scripts.closed_eval import evaluate


class Double:
    backend = "test_double"

    def __init__(self):
        self.scene = {
            "env_params": {"dt": 1 / 60, "max_timesteps": 3},
            "static_env_params": {"frame_skip": 2},
        }

    def step(self, state, controls):
        # Alternate rows end via event at step two or timeout at three.
        event = ((state.step == 1) & (jnp.arange(controls.shape[0]) % 2 == 0)).astype(jnp.int32)
        q = state.q.at[:, 0].add(-0.1 * controls[:, 4])
        return state._replace(q=q, step=state.step + 1, event=event, score=state.score + event, reward=event.astype(jnp.float32))


def test_gae_bootstrap_and_reset():
    # Timeout at row one uses final value 10. Terminal at row two ignores 99.
    a, target = ppo.gae(
        jnp.array([1.0, 2.0, 3.0, 4.0]),
        jnp.array([0.0, 1.0, 2.0, 3.0]),
        jnp.array([1.0, 10.0, 99.0, 6.0]),
        jnp.array([False, False, True, False]),
        jnp.array([False, True, False, False]),
        0.5,
        0.5,
    )
    np.testing.assert_allclose(a, [3.0, 6.0, 1.0, 4.0])
    np.testing.assert_allclose(target, [3.0, 7.0, 3.0, 7.0])
    np.testing.assert_allclose(ppo.standardize(jnp.array([1.0, 3.0])), [-1.0, 1.0])
    np.testing.assert_array_equal(ppo.standardize(jnp.ones(4)), jnp.zeros(4))


def test_clipping_sign_entropy_and_fixed_likelihoods():
    old = jnp.zeros(4)
    new = jnp.log(jnp.array([1.6, 0.5, 0.5, 1.6]))
    adv = jnp.array([1.0, -1.0, 1.0, -1.0])

    def loss(x, y):
        return ppo.clipped_loss(x, y, adv, 0.2)

    np.testing.assert_allclose(loss(new, old), -(1.2 - 0.8 + 0.5 - 1.6) / 4, atol=1e-6)
    gx, gy = jax.grad(loss, argnums=(0, 1))(new, old)
    np.testing.assert_allclose(gx, [0.0, 0.0, -0.125, 0.4], atol=1e-6)
    np.testing.assert_array_equal(gy, np.zeros(4))
    lp, entropy = ppo.gaussian(jnp.array([[0.0], [1.0]]), jnp.zeros((2, 1)), jnp.zeros(1))
    np.testing.assert_allclose(lp, -0.5 * np.log(2 * np.pi) - np.array([0.0, 0.5]))
    np.testing.assert_allclose(entropy, 0.5 * np.log(2 * np.pi * np.e))


def test_training_resume_and_policy_export(tmp_path):
    cfg = ppo.options()
    assert (cfg.num_envs, cfg.horizon, cfg.epochs, cfg.lr) == (32, 4, 4, 0.0003)
    with pytest.raises(ValueError):
        replace(cfg, minibatches=5)
    cfg = replace(cfg, num_envs=4, updates=2, resume_at=1)
    env = ThrustControl(Double(), load_variants(Path("fixtures"), sha("fixtures/h4.xml")))
    task = ThrustTask(Config())
    result = ppo.train(task, Built(env, SamplerSpace("env", 0)), 11, tmp_path, cfg)
    assert result["actor_change"] > 0 and result["resumed_at"] == 1
    assert result["terminated"] == 8 and result["truncated"] == 4
    assert result["transitions"] == 32
    assert result == read(tmp_path / "training.json")
    config = read(tmp_path / "config.json")["values"]
    assert config["run.updates"] == 2
    assert (config["task.env"], config["task.family"]) == ("thrust", "playgrad_cuda")
    assert read(tmp_path / "resume.json")["checkpoint_sha256"] == sha(tmp_path / "ckpt/full_000001.npz")
    # Restore all optimizer, normalizer, PRNG and simulator leaves and replay the second window.
    optimizer = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adam(cfg.lr))
    template = ppo.initial(env, 11, cfg, optimizer)
    run = ppo.restore(tmp_path / "ckpt/full_000001.npz", template, 1)
    assert run["norm"][2] > 16
    update = ppo.make_update(env, cfg, optimizer)
    live, _ = update(template)
    for a, b in zip(jax.tree.leaves(live), jax.tree.leaves(run), strict=True):
        np.testing.assert_array_equal(a, b)
    live, _ = update(live)
    final = ppo.restore(tmp_path / "ckpt/full_000002.npz", template, 2)
    for a, b in zip(jax.tree.leaves(live), jax.tree.leaves(final), strict=True):
        np.testing.assert_array_equal(a, b)
    predicted = load(tmp_path, 2)(final["state"].residual)
    expected, _ = ppo.predictions(final["params"], final["norm"], final["state"].residual)
    np.testing.assert_allclose(predicted, jnp.clip(expected, -1, 1), atol=1e-6)
    evaluate(tmp_path, "mujoco_cpu")
    physical = read(tmp_path / "mujoco_cpu.json")
    assert physical["trained"]["trials"] == physical["initial"]["trials"] == 33
    for row in read(tmp_path / "mujoco_cpu-trained.json"):
        assert np.isfinite(row["score"]) and row["actions"]
        assert all(0 <= a <= 1 for a in row["actions"])


def test_dense_matched_checkpoints_do_not_change_ppo(tmp_path, monkeypatch):
    from nablapo.core import checkpoint
    from reference.h4_dense import weights
    from scripts.gpu_worker import check_ppo

    cfg = replace(ppo.options(), matched=True, horizon=8, updates=34, resume_at=17)
    env = ThrustControl(Double(), load_variants(Path("fixtures"), sha("fixtures/h4.xml")))
    built = Built(env, SamplerSpace("env", 0))
    task = ThrustTask(Config())
    sparse, dense = tmp_path/"sparse", tmp_path/"dense"
    monkeypatch.delenv("PLAYGRAD_DENSE", raising=False)
    ppo.train(task, built, 92, sparse, cfg)
    monkeypatch.setenv("PLAYGRAD_DENSE", "1")
    record = ppo.train(task, built, 92, dense, cfg)
    assert record["full_checkpoints"] == 35 and record["optimizer_steps"] == 34*16
    assert not (dense/"resume.json").exists()
    assert len(list((sparse/"ckpt").glob("full_*.npz"))) == 2
    assert len(list((dense/"ckpt").glob("actor_*.npz"))) == 3
    check_ppo(dense, cfg.updates)
    values = read(dense/"config.json")["values"]
    assert values["learner.num_envs"] == 32 and values["learner.window.horizon"] == 8
    for i, (old, new) in enumerate(zip(read(sparse/"metrics.json"), read(dense/"metrics.json"), strict=True), 1):
        assert new.pop("optimizer_steps") == 16*i
        for key in ("elapsed_s", "update_s", "device_peak_bytes"):
            old.pop(key)
            new.pop(key)
        assert old == new

    for i in range(cfg.updates+1):
        path = dense/f"ckpt/full_{i:06d}.npz"
        data, meta = checkpoint.read(path)
        actor = weights(path, i)
        assert meta["env_steps"] == i*256
        assert meta["optimizer_steps"] == int(data["optimizer/[1][0].count"]) == i*16
        assert {"params", "norm", "optimizer", "state", "pool", "key", "actor"} == set(checkpoint.names(data))
        assert any(k.startswith("params/['critic']") for k in data)
        if i in (0, 32, cfg.updates):
            light = weights(dense/f"ckpt/actor_{i:06d}.npz", i)
            for a, b in zip(actor, light, strict=True):
                np.testing.assert_array_equal(a, b)
        if i in (0, cfg.updates):
            baseline, _ = checkpoint.read(sparse/"ckpt"/path.name)
            for k, value in baseline.items():
                np.testing.assert_array_equal(data[k], value)

    # Continue a non-exported midpoint from its saved Adam, RNG, world and pool state.
    optimizer = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adam(cfg.lr))
    template = ppo.initial(env, 92, cfg, optimizer)
    mid = ppo.restore(dense/"ckpt/full_000017.npz", template, 17)
    after, _ = ppo.make_update(env, cfg, optimizer)(mid)
    expected = ppo.restore(dense/"ckpt/full_000018.npz", template, 18)
    for a, b in zip(jax.tree.leaves(after), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b)
