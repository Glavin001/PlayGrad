"""Real native replay through an external task family and the unchanged state learner."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from nablapo.config import resolve
from nablapo.config.schema import ConfigError
from nablapo.core.windows import batched
from nablapo.tasks import registry

from playgrad import edge, edge_task, inference, mixed
from playgrad.files import read, sha
from playgrad.task_lane import TaskLane


def build():
    edge_task.register()
    edge_task.register()
    cfg = resolve(
        Path("configs/small.toml"), ["task.family=playgrad_edge", "task.env=demo/ball_edge"]
    ).config.task
    assert registry.get(cfg.family) is edge_task.EdgeTask
    return registry.get(cfg.family)(cfg).build({"batch_sizes": (6,)})


def test_registered_jitted_branches_match_real_episodes():
    built = build()
    with pytest.raises(ConfigError):
        edge_task.Config(env="aim")
    env = built.env
    assert built.space.kind == "pool" and built.space.n == 6 and env.dt == edge.DT
    ops = batched(env, {})
    step = jax.jit(ops["step"])
    s = env.batch_reset(jax.random.PRNGKey(12), 6)
    direct = [edge.Edge(*scenario) for scenario in edge_task.SCENARIOS]
    states = [level.reset() for level in direct]
    fixtures = read("reports/edge.json")["scenarios"]
    assert built.record["physics"]["model_sha256"] == [
        fixtures["/".join(scenario)]["model_sha256"] for scenario in edge_task.SCENARIOS
    ]
    first = env.compact(s)
    for tick in range(edge.HORIZON):
        command = jnp.full((6, 1), 0.82 if tick < edge.PULSE else 0.0, dtype=jnp.float32)
        prev = s
        s = step(prev, command)
        if tick == 9:
            s = ops["restore"](env.compact(s))
        rewards, terms = ops["reward"](prev, s, command)
        assert set(terms) == {"crossing"}
        for i, level in enumerate(direct):
            states[i] = level.step(states[i], float(command[i, 0]))
            assert edge_task.unpack(s.scene["snapshot"][i]) == states[i]
            assert float(rewards[i]) == states[i]["reward"]
    hist, goal = ops["policy_obs"](s, s.key)
    assert hist.shape == (6, 14) and goal.shape == (6, 0)
    assert ops["hazard_features"](s).shape == (6, 0)
    assert ops["truncated"](s).all() and not ops["terminated"](s).any()
    ended = step(s, jnp.ones((6, 1)))
    np.testing.assert_array_equal(ended.scene["snapshot"], s.scene["snapshot"])
    restored = ops["restore"](first)
    assert np.array_equal(restored.ep, np.zeros(6))
    assert [v["score"] for v in states] == [1, 1, 1, 1, 0, 0]


def test_lane_mask_final_observation_and_reset():
    lane = TaskLane(build().env, 2, jax.random.PRNGKey(1))
    assert lane.mask.tolist() == [True, False, False, False, False, False]
    initial = lane.obs()
    assert not initial[14:].any()
    for _ in range(edge.HORIZON):
        after, _, _, term, trunc, applied, _ = lane.advance(np.array([-2.0, 1.0, 2.0, 3.0, 4.0, 5.0]))
        assert applied.tolist() == [-1.0]
    assert not term and trunc and lane.steps == 0
    assert not np.array_equal(after, initial)
    np.testing.assert_array_equal(lane.obs(), initial)


def test_frozen_actor_replays_registered_level():
    folder = Path("reports/edge-extension")
    report = read(folder / "evaluation.json")
    assert read(folder / "terminal.json")["status"] == "completed"
    assert report["training_steps"] == 12 * edge.HORIZON
    assert len(report["updates"]) == mixed.BATCHES
    assert report["actor_changed"] and report["exact_replay"] and report["export_error"] < 1e-4
    assert not report["build"]["physics_gradient"]
    ckpt = folder / f"ckpt/actor_{mixed.BATCHES:06d}.npz"
    assert sha(ckpt) == report["actor_sha256"]
    policy = inference.load(folder, mixed.BATCHES, raw=True)
    env = build().env
    lanes = [TaskLane(env, i, jax.random.PRNGKey(3)) for i in range(6)]
    sample = mixed.collect(lanes, edge.HORIZON, policy)
    np.testing.assert_array_equal(sample["reward"].sum(axis=0), report["final_returns"])
    np.testing.assert_array_equal(sample["event"], sample["reward"])
