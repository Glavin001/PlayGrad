"""Pinned learner configuration, public time masks, and independent inference checks."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from nablapo.config import resolve
from nablapo.core import checkpoint
from nablapo.nets import actor
from nablapo.tasks.bench.env import BenchEnv

from playgrad.files import read, sha
from playgrad.inference import load
from playgrad.levels import Level
from playgrad.official_bridge import OfficialControl
from playgrad.official_bridge_task import SCENE, KinetixTask, Plant
from playgrad.planar import PlanarLevel
from scripts.official_bridge_budget import release
from scripts.official_bridge_receipt import OUT, citations, compare, learner_hash
from scripts.official_bridge_task import configs
from scripts.planar_probe import diagnostic


def test_exact_release_config_and_logged_update():
    summary = read(OUT / "audit.json")
    assert citations() == summary["citations"]
    assert all(sha(OUT / name) == digest for name, digest in summary["files"].items())
    base, smoke, _ = configs()
    official = release()
    assert (
        len(summary["release_overrides"]) == 2
        and "run.updates" not in summary["release_overrides"]
    )
    for run, config in (("release", official), ("cli", smoke)):
        resolved = resolve(OUT / run / "config.resolved.toml")
        assert resolved.config == config.config
        assert learner_hash(resolved) == learner_hash(base) == summary["learner"]
    assert compare(OUT / "cli", OUT / "release") == summary["equal_log_fields"]
    assert official.config.run.updates == 24414 and smoke.config.run.updates == 1
    assert smoke.config.learner.schedule.decay_steps == 24414
    assert summary["checkpoint"]["normalizer_rows"] == 4096


def test_true_episode_lengths_and_control_map():
    cfg = release().config
    env = KinetixTask(cfg.task).make_env()
    assert env.time_limit == 256 < cfg.learner.window.max_episode_steps == 1000
    assert env.applied.__func__ is BenchEnv.applied
    u = jnp.array([-2.0, -0.5, 0.25, 2.0, -1.0, 0.5])
    np.testing.assert_allclose(env.applied(u), np.clip(u, -0.9999, 0.9999), atol=1e-7)
    np.testing.assert_array_equal(
        jax.grad(lambda a: env.applied(a).sum())(u), np.ones(6)
    )
    state = env.with_age(
        env.batch_reset(jax.random.PRNGKey(0), 3), jnp.array([0, 255, 999])
    )
    np.testing.assert_array_equal(state.ep, 0)
    restored = env.restore(env.compact(state))
    for a, b in zip(jax.tree.leaves(state), jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(a, b)
    s = env.task.unpack(state.ts)
    scene = s.scene._replace(
        step=jnp.array([255, 256, 256]), event=jnp.array([0, 0, 1])
    )
    end = state._replace(ts=env.task.pack(s._replace(ep=scene.step, scene=scene)))
    np.testing.assert_array_equal(env.terminated(end), [False, False, True])
    np.testing.assert_array_equal(env.truncated(end), [False, True, False])


@pytest.mark.parametrize(
    "name,width", [(SCENE, 140), ("s/h2_one_wheel_car", 140), ("m/arm_left", 247)]
)
def test_native_reset_and_goal_bound(name, width):
    plant = Plant(scene=name)
    obs = plant.obs(plant.reset(jax.random.PRNGKey(0), 1))
    assert obs.shape == (1, width) and plant.nu == 6
    assert 1 < plant.max_reward < np.inf
    index = read(OUT.parent / "original/index.json")["files"][name]
    with np.load(
        OUT.parent / "original" / index["file"], allow_pickle=False
    ) as original:
        np.testing.assert_allclose(
            obs[0], original["reset_symbolic_flat"], atol=3e-6, rtol=0
        )


def test_flat_uses_step_without_manifold_tape():
    # CPU interface double. No claim about execution of a CUDA kernel.
    engine = diagnostic(PlanarLevel(SCENE))
    proxy = SimpleNamespace(level=Level(SCENE), reset=engine.reset, step=engine.step)
    plant = Plant(engine=proxy)
    with pytest.raises(ValueError, match="manifold tape"):
        OfficialControl(proxy, mode="symbolic_entity")
    ts = plant.reset(jax.random.PRNGKey(0), 1)
    assert ts.aux["pairs"] is None
    after = jax.jit(plant.step)(ts, jnp.ones((1, 6)))
    assert after.t[0] == 1 and np.isfinite(plant.obs(after)).all()
    np.testing.assert_array_equal(after.aux["prev_a"], np.ones((1, 6)))


def test_saved_policies_act_on_original_observations():
    summary = read(OUT / "audit.json")
    curves = read(OUT / "native/native-curve.json")
    assert curves["inference"] == sha("upstream/NablaPO/src/nablapo/policy/load.py")
    run = OUT / "cli"
    assert curves["policy"] == sha(run / "policy_spec.json")
    network = read(run / "policy_spec.json")["network"]
    spec = actor.ActorSpec(**network)
    init = actor.init(jax.random.PRNGKey(1), spec)
    net = actor.make(spec)[0]
    assert [row["update"] for row in curves["rows"]] == [0, 1]
    for row in curves["rows"]:
        update = row["update"]
        path = run / f"ckpt/actor_{update:06d}.npz"
        assert sha(path) == row["actor"] and row["source"] == sha(
            "reference/official_bridge_policy.py"
        )
        arrays, meta = checkpoint.read(path)
        assert meta["actor"] == "ema"
        p = checkpoint.restore(arrays, "actor", init)
        tape = OUT / f"native/{update:06d}/native.npz"
        assert sha(tape) == row["trajectory"]
        with np.load(tape, allow_pickle=False) as data:
            o = data["observations"]
            assert o.shape == (row["steps"], 140)
            action = np.clip(net(p, jnp.array(o), jnp.empty((len(o), 0))), -1.0, 1.0)
            np.testing.assert_allclose(action, data["actions"], atol=1e-6, rtol=0)
            np.testing.assert_allclose(
                load(run, update)(o), data["actions"], atol=1e-6, rtol=0
            )
            assert data["rewards"].sum() == pytest.approx(row["score"], abs=2e-6)
            assert not row["solved"] and row["event"] == "hazard"
    original = curves["rows"][-1]["score"]
    bench = read(run / "eval_bench_nominal.json")["results"]["1"]
    assert bench["episodes"] == 128 and bench["actor"] == "ema"
    assert (
        abs(bench["return"] - original) == summary["absolute_return_difference"] < 1e-5
    )
