"""Opt-in family adapter and one real learner update, using CPU diagnostic free motion."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from nablapo.core import checkpoint

from playgrad import family_task as ft
from playgrad import planar_engine
from playgrad.families import digest, model_info
from playgrad.files import read, sha, write
from playgrad.levels import Level
from playgrad.planar import PlanarLevel
from scripts import family_dense, family_train
from scripts.planar_probe import diagnostic
from tests.test_family_task import packaged

NAME = "s/h2_one_wheel_car"
DIAGNOSTIC = "cpu_free_step_numerical_diagnostic"


@pytest.fixture()
def package(tmp_path, monkeypatch):
    directory = packaged(Level(NAME), tmp_path / "family")
    monkeypatch.setattr(ft, "PLANAR_ROOT", tmp_path / "planar")
    write(
        ft.PLANAR_ROOT / NAME / "manifest.json",
        {
            "level": NAME,
            "original": sha(directory / "manifest.json"),
            "info": model_info(PlanarLevel(NAME)),
        },
    )
    return directory


def test_planar_manifest_and_original_remain_distinct(package):
    original, case, _, info = ft.load_family(package)
    level, staged, _, planar = ft.load_family(package, True)
    assert type(original) is Level and isinstance(level, PlanarLevel)
    assert digest(level.xml) == planar["xml_sha256"] != info["xml_sha256"]
    assert planar["source_xml_sha256"] == info["xml_sha256"] == digest(original.xml)
    assert staged["reset"] == level.reset() and case["reset"] == original.reset()
    assert planar["reset_sha256"] == digest(staged["reset"])
    assert not ft.Config().planar
    path = ft.PLANAR_ROOT / NAME / "manifest.json"
    data = read(path)
    data["info"]["reset_sha256"] = digest(case["reset"])
    write(path, data)
    with pytest.raises(ValueError, match="disagree"):
        ft.load_family(package, True)


def test_planar_pools_restore_and_evaluation_state():
    level = PlanarLevel(NAME)
    engine = diagnostic(level)
    env = ft.FamilyControl(engine, level)
    state = env.batch_reset(jax.random.PRNGKey(3), 2)
    scene = state.scene._replace(
        event=jnp.array([1, 0]), contact_impulses=state.scene.contact_impulses.at[0].set(2.0)
    )
    state = state._replace(scene=scene)
    assert isinstance(env.restore(env.compact(state)).scene, planar_engine.PlanarState)
    after = jax.jit(env.batch_step)(state, jnp.ones((2, env.action_dim)))
    np.testing.assert_array_equal(after.scene.contact_impulses[0], 2.0)
    np.testing.assert_array_equal(after.scene.step, [0, 1])
    np.testing.assert_array_equal(
        env.restore(env.compact(after)).scene.joint_impulses, after.scene.joint_impulses
    )
    assert np.any(np.asarray(after.scene.joint_impulses[1]) != 0)

    # No physical fallback during evaluation. The injected advance function must
    # receive the full planar initial state, including both impulse arrays.
    def stop(batch, commands):
        assert isinstance(batch, planar_engine.PlanarState)
        assert commands.shape == (2, 6)
        assert not batch.contact_impulses.any() and not batch.joint_impulses.any()
        return batch._replace(event=jnp.ones_like(batch.event))

    rows = family_train.replay(
        level,
        env.active,
        lambda x: np.zeros((len(x), 1)),
        ft.velocities(level, evaluation=True)[:2],
        stop,
        engine.reset,
    )
    assert all(r["terminated"] and len(r["actions"]) == 1 for r in rows)


def test_upstream_planar_diagnostic(package, tmp_path, monkeypatch):
    from nablaengine import jax_ffi

    def engine(level):
        backend = diagnostic(level)
        backend.backend = DIAGNOSTIC
        backend.info = {"built": False, "engine": DIAGNOSTIC}
        return backend

    monkeypatch.setattr(ft, "require_cuda", lambda: None)
    monkeypatch.setattr(planar_engine, "PlanarEngine", engine)
    monkeypatch.setattr(jax_ffi, "read_diagnostics", lambda **kw: {})
    out = tmp_path / "task"
    report = family_dense.train(package, 90, out, 1, planar=True)
    assert report["backend"] == DIAGNOSTIC
    assert (
        report["xml_sha256"] == read(ft.PLANAR_ROOT / NAME / "manifest.json")["info"]["xml_sha256"]
    )
    assert report["checkpoints"] == [0, 1] and report["transitions"] == 128
    assert report["actor_change"] > 0 and report["episode_starts"] == 32
    assert read(out / "config.json")["values"]["task.planar"] is True
    with np.load(out / "windows.npz", allow_pickle=False) as tape:
        assert np.isfinite(tape["grad_a"]).all() and np.linalg.norm(tape["grad_a"]) > 0
        np.testing.assert_array_equal(tape["term_age"][:, :, 0], [[0, 1, 2, 3]])
    history = read(out / "history.json")
    for i, row in enumerate(history["rows"]):
        path = out / f"ckpt/full_{i:06d}.npz"
        assert sha(path) == row["full"]
        arrays, meta = checkpoint.read(path)
        assert meta["update"] == i
        for name in ("state", "probs"):
            for field in ("joint_impulses", "contact_impulses"):
                value = arrays[f"{name}/.scene.{field}"]
                assert np.isfinite(value).all()
                if i and name == "state":
                    assert np.any(value != 0)
                else:
                    assert not value.any()
    with pytest.raises(ValueError, match="differ"):
        family_train.evaluate(package, 90, out, "mujoco_cpu")
