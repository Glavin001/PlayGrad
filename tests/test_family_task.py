"""CPU contract checks. Dynamics are explicit doubles throughout these tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad import family_task as ft
from playgrad.families import PACKAGE_FILES, REPRESENTATIVES, digest, inputs
from playgrad.files import read, sha, write
from playgrad.levels import Level
from scripts import family_train


class Double:
    backend = "test_only"

    def __init__(self, model, scene, reset):
        self.info = {"built": False, "engine": "test_only"}
        self.scene = scene

    def step(self, s, u):
        # Artificial linear action sensitivity for the blue wheel pose.
        v = s.v.at[:, 3].add(0.2 * u[:, 0])
        return s._replace(q=s.q + 0.04 * v, v=v, step=s.step + 1, reward=-v[:, 3])


def packaged(level, root):
    # No GPU codegen and no real trajectories in a CPU wiring test.
    write(root / "case.json", {"level": level.level_id, "scene": level.scene, "reset": level.reset()})
    write(root / "reference.json", {})
    (root / "model.xml").write_text(level.xml)
    info = {
        "active": inputs(level)[0],
        "scene_sha256": digest(level.scene),
        "xml_sha256": digest(level.xml),
        "dynamic_ids": list(level.slots),
    }
    write(
        root / "manifest.json",
        {"files": {k: sha(root / k) for k in PACKAGE_FILES}, "version": 1, "info": info},
    )
    return root


@pytest.mark.parametrize("task", list(REPRESENTATIVES.values()))
def test_family_views_and_splits(task):
    level = Level(task)
    train, test = ft.velocities(level), ft.velocities(level, evaluation=True)
    assert train.shape == (128, level.model.nv) and test.shape == (33, level.model.nv)
    np.testing.assert_array_equal(test[0], level.reset()["v"])
    assert len(np.unique(np.vstack([train, test]), axis=0)) == 161
    np.testing.assert_allclose((train - test[0]) @ ft.anchor_constraints(level).T, 0, atol=1e-11)
    q = np.tile(level.reset()["q"], (2, 1))
    x = ft.features(level, q, test[:2])
    assert x.shape == (2, 4 * len(level.goal_pairs) + 5 * len(level.moving))
    np.testing.assert_allclose(ft.features(level, jnp.float32(q), jnp.float32(test[:2]), jnp), x, atol=1e-6)
    active = inputs(level)[0]
    a = np.linspace(-1.5, 1.5, 3 * len(active)).reshape(3, -1)
    u = ft.commands(a, active)
    assert u.shape == (3, 6)
    for j in range(6):
        if j not in active:
            np.testing.assert_array_equal(u[:, j], 0.0)
        else:
            raw = np.clip(a[:, active.index(j)], -1, 1)
            np.testing.assert_allclose(u[:, j], raw if j < 4 else (raw + 1) / 2)


def test_engine_gradient_and_end_masks():
    level = Level(REPRESENTATIVES["one-wheel-car"])
    env = ft.FamilyControl(Double(level.model, level.scene, level.reset()), level)
    state = env.batch_reset(jax.random.PRNGKey(9), 4)
    scene = state.scene._replace(event=jnp.array([0, 1, -1, 0]), step=jnp.array([0, 4, 4, env.limit]))
    state = state._replace(scene=scene)

    def objective(u):
        after = env.batch_step(state, u)
        r, terms = jax.vmap(env.reward)(state, after, u)
        return r.sum(), (after, terms["native"])

    u = jnp.zeros((4, 1))
    (_, (after, reward)), grad = jax.jit(jax.value_and_grad(objective, has_aux=True))(u)
    np.testing.assert_array_equal(after.scene.step, [1, 4, 4, env.limit])
    np.testing.assert_array_equal(reward[1:], 0.0)
    np.testing.assert_array_equal(grad[1:], 0.0)
    assert grad[0, 0] < -0.01
    h = 0.005
    finite = (objective(u + h)[0] - objective(u - h)[0]) / (2 * h)
    np.testing.assert_allclose(grad[0, 0], finite, atol=0.001)
    np.testing.assert_array_equal(env.restore(env.compact(after)).residual, after.residual)


def test_family_train_and_reload(tmp_path, monkeypatch):
    from nablaengine import jax_ffi

    package = packaged(Level(REPRESENTATIVES["one-wheel-car"]), tmp_path / "package")
    out = tmp_path / "run"
    monkeypatch.setattr(ft, "Engine", Double)
    monkeypatch.setattr(ft, "require_cuda", lambda: None)
    monkeypatch.setattr(jax_ffi, "read_diagnostics", lambda **kw: {})
    report = family_train.train(package, 90, out, updates=2, restore_test=True)
    assert report["actor_change"] > 0 and report["transitions"] == 256
    assert read(out / "resume.json")["final_update"] == 2

    def fake_step(self, s, action):
        assert np.max(abs(action)) <= 1 and not action[1:].any()
        assert not s["event"]
        hit = s["step"] == 1
        return dict(s, event=int(hit), score=float(hit), step=s["step"] + 1)

    monkeypatch.setattr(Level, "step", fake_step)
    scores = family_train.evaluate(package, 90, out, "mujoco_cpu")
    assert scores["initial"]["trials"] == scores["trained"]["successes"] == 33
    assert scores["trained"]["steps"] == 2
    with pytest.raises(ValueError, match="package"):
        family_train.evaluate(package, 91, out, "mujoco_cpu")


def test_native_training_has_no_midpoint_restart(tmp_path,monkeypatch):
    from nablaengine import jax_ffi
    package = packaged(Level(REPRESENTATIVES["one-wheel-car"]), tmp_path/"package")
    out = tmp_path/"native"
    monkeypatch.setattr(ft,"Engine",Double)
    monkeypatch.setattr(ft,"require_cuda",lambda: None)
    monkeypatch.setattr(jax_ffi,"read_diagnostics",lambda **kw:{})
    result = family_train.train(package,90,out,updates=4)
    assert result["uninterrupted"] and not (out/"resume.json").exists()
    assert result["episode_starts"]==32
    assert result["checkpoints"]==list(range(5))
    assert all((out/f"ckpt/actor_{i:06d}.npz").is_file() for i in range(5))
