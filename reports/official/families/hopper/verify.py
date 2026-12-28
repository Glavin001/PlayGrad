"""Replay the frozen Hopper witness in original, unmodified Kinetix/Jax2D."""
from importlib.metadata import version
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.spaces import ActionType, ObservationType

from playgrad.files import read, sha, write
from pulses import KEY, LEVEL, start

HERE = Path(__file__).parent
EASY = LEVEL + "_easy"
SOURCE = Path("upstream/Kinetix/kinetix")
SCENES = {name: SOURCE / "levels" / (name + ".json") for name in (LEVEL, EASY)}


def scene_check():
    digests = read("locks/inventory.json")["level_files"]
    for name, path in SCENES.items():
        assert sha(path) == digests[name + ".json"]
    hard, easy = map(read, SCENES.values())
    assert hard["env_state"]["polygon"][0]["role"] == 3
    hard["env_state"]["polygon"][0]["role"] = 0  # compare parsed metadata only
    assert hard == easy


def controls():
    data = read(HERE / "pulses.json")
    assert data["level"] == LEVEL
    holds = np.asarray(data["holds"], np.int32)
    active = np.repeat(holds[:, 1:], holds[:, 0], axis=0)
    assert set(np.unique(active)) == {-1, 0, 1}
    return np.pad(active.astype(np.float32), ((0,0),(0,3)))


def replay(level, movement, discrete):
    if discrete:
        actions = np.where(movement == -1, 2, movement).astype(np.int32)
        kind, obs = ActionType.MULTI_DISCRETE, ObservationType.SYMBOLIC_ENTITY
    else:
        actions = movement
        kind, obs = ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT
    state, env, params = start(level, kind, obs)
    assert params.max_timesteps == 256 and env.static_env_params.frame_skip == 2
    assert params.dense_reward_scale == 0.1 and int(state.timestep) == 0
    assert not np.asarray(state.motor_auto).any()
    np.testing.assert_array_equal(state.motor_bindings[:3], [0, 1, 2])
    np.testing.assert_array_equal(state.polygon_shape_roles[4:9], [1, 0, 0, 0, 2])
    assert int(state.polygon_shape_roles[0]) == (3 if level == LEVEL else 0)

    def frame(s):
        p = s.polygon
        return np.column_stack((p.position[4:8], p.rotation[4:8],
                                p.velocity[4:8], p.angular_velocity[4:8]))

    frames, rewards, distances = [frame(state)], [], []
    for i, action in enumerate(actions, 1):
        assert i <= params.max_timesteps
        command = jnp.asarray(action)
        processed = env.action_type.process_action(command, state, env.static_env_params)
        np.testing.assert_array_equal(processed[:3], movement[i-1, :3])
        _, state, reward, done, info = env.step(KEY, state, command, params)
        frames.append(frame(state))
        rewards.append(float(reward))
        distances.append(float(info["distance"]))
        assert int(state.timestep) == i and np.isfinite(frames[-1]).all()
        assert bool(done) == bool(info["GoalR"]) == (i == len(actions))
    assert len(actions) == 113
    poses = np.stack(frames)
    trace = dict(q=poses[:, :, :3].reshape(len(poses), -1),
                 v=poses[:, :, 3:].reshape(len(poses), -1),
                 rewards=np.asarray(rewards, np.float32),
                 distances=np.asarray(distances, np.float32))
    expected = 1 + (distances[0] - distances[-1]) * params.dense_reward_scale
    np.testing.assert_allclose(sum(rewards), expected, atol=1e-6, rtol=0)
    summary = dict(level=level, action_type=kind.name, observation=obs.name,
                   steps=i, first_goal=i, score=sum(rewards), last_reward=rewards[-1],
                   end_distance=distances[-1], terminal=bool(done), GoalR=bool(info["GoalR"]))
    return summary, trace


def verify(out):
    scene_check()
    assert jax.default_backend() == "cpu"
    actions = controls()
    summary, reference = [], None
    for name in (LEVEL, EASY):
        for discrete in (False, True):
            row, arrays = replay(name, actions, discrete)
            if reference is None:
                reference = arrays
            for k in reference:
                np.testing.assert_array_equal(arrays[k], reference[k])
            print(row, flush=True)
            summary.append(row)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "witness.npz").open("xb") as f:
        np.savez_compressed(f, actions=actions, **reference)
    write(out / "original.json", {
        "checks": summary, "identical_motion_rewards_and_distances": True,
        "body_order": [4, 5, 6, 7], "jax": jax.__version__, "jax2d": version("jax2d"),
        "witness_sha256": sha(out / "witness.npz"),
        "source_sha256": {str(p): sha(p) for p in [
            *SCENES.values(), SOURCE / "environment/env.py", SOURCE / "environment/utils.py",
            HERE / "pulses.json", HERE / "pulses.py", HERE / "verify.py"
        ]},
    })


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
