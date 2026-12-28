"""Replay the unmodified learner's light checkpoint in isolated Kinetix/Jax2D."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.environment.wrappers import LogWrapper
from kinetix.util.saving import load_from_json_file

from playgrad.files import read, sha, write
from nablapo.core import checkpoint
from nablapo.policy import Policy
from nablapo.policy.spec import flat_params
from scripts.official_nabla import package_check


def load(run, update):
    """Map the saved MLP tree into the upstream NumPy inference API."""
    spec = read(run / "policy_spec.json")
    arrays, meta = checkpoint.read(run / f"ckpt/actor_{update:06d}.npz")
    if meta["update"] != update or meta["actor"] != "ema" or spec["network"]["family"] != "mlp":
        raise ValueError("Expected the requested light EMA checkpoint")
    layers = len(spec["network"]["hidden"]) + 1
    tree = {"net": [[arrays[f"actor/['net'][{i}][{j}]"] for j in range(2)] for i in range(layers)],
            "obs_norm": tuple(arrays[f"actor/['obs_norm'][{i}]"] for i in range(2))}
    policy = Policy(spec, flat_params(tree))

    def predict(obs):
        a = policy.act(np.asarray(obs)[None], np.zeros((1, 0), dtype=np.float32))
        if not np.isfinite(a).all():
            raise FloatingPointError("Nonfinite original policy output")
        return policy.targets(a)[0]
    return predict


def simulation(level):
    base, fixed, params = load_from_json_file(level)
    env = LogWrapper(
        make_kinetix_env(
            ActionType.CONTINUOUS,
            ObservationType.SYMBOLIC_FLAT,
            None,
            params,
            fixed,
            auto_reset=False,
        )
    )
    key = jax.random.PRNGKey(1)
    obs, state = env.reset(key, params, base)

    def one(state, action):
        return env.step(key, state, action, params)

    return params, obs, state, jax.jit(one)


def episode(run, level, update, out, sim):
    out.mkdir(parents=True, exist_ok=True)
    actor = load(run, update)
    params, obs, state, step = sim
    actions, rewards, observations = [], [], []
    for _ in range(params.max_timesteps):
        observations.append(np.asarray(obs))
        action = -1.0 + (actor(obs) + 1.0) * 0.5 * 2.0  # BenchEvaluator control map
        actions.append(action)
        previous = state.env_state.last_distance
        obs, state, r, done, info = step(state, jnp.asarray(action))
        rewards.append(float(r))
        if bool(done):
            break
    else:
        raise AssertionError("Expected a completed canonical episode")
    if not bool(info["returned_episode"]):
        raise AssertionError("Missing episode record")
    score = float(info["returned_episode_returns"])
    np.testing.assert_allclose(score, sum(rewards), rtol=0, atol=5e-6)
    assert len(actions) == int(info["returned_episode_lengths"])
    before_distance = float(previous)
    dense = (
        (before_distance - float(info["distance"])) * params.dense_reward_scale
        if before_distance != -1
        else 0.0
    )
    terminal_reward = rewards[-1] - dense
    event_id = round(terminal_reward)
    np.testing.assert_allclose(terminal_reward, event_id, atol=2e-6)
    event = {-1: "hazard", 0: "timeout", 1: "goal"}[event_id]
    assert (event_id == 1) == bool(info["returned_episode_solved"])
    assert event_id or len(actions) == params.max_timesteps
    assert all(np.isfinite(x).all() for x in (actions, rewards, observations))
    np.savez_compressed(
        out / "native.npz", actions=actions, rewards=rewards, observations=observations
    )
    write(
        out / "native.json",
        {
            "level": level,
            "update": update,
            "steps": len(actions),
            "event": event,
            "score": score,
            "jax": jax.__version__,
            "solved": bool(info["returned_episode_solved"]),
            "end_distance": float(info["distance"]),
            "first_action": actions[0].tolist(),
            "last_reward": rewards[-1],
            "source": sha(__file__),
            "actor": sha(run / f"ckpt/actor_{update:06d}.npz"),
            "trajectory": sha(out / "native.npz"),
        },
    )

    return read(out / "native.json")


def rollout(run, level="s/h4_thrust_aim", update=1, out=None, all_actors=False):
    if out is None:
        out = run
    package_check("cheetah-run")
    sim = simulation(level)
    if not all_actors:
        return episode(run, level, update, out, sim)
    rows = []
    for path in sorted((run / "ckpt").glob("actor_*.npz")):
        index = int(path.stem.split("_")[1])
        row = episode(run, level, index, out / f"{index:06d}", sim)
        rows.append(row)
        print(index, row["event"], row["score"], flush=True)
    if not rows:
        raise ValueError("No light checkpoints found")
    write(
        out / "native-curve.json",
        {
            "level": level,
            "rows": rows,
            "inference": sha("upstream/NablaPO/src/nablapo/policy/load.py"),
            "policy": sha(run / "policy_spec.json"),
        },
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--level", default="s/h4_thrust_aim")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--update", type=int, default=1)
    selection.add_argument("--all", dest="all_actors", action="store_true")
    parser.add_argument("--out", type=Path)
    rollout(**vars(parser.parse_args()))
