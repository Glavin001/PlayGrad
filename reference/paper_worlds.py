"""Tagged v0.1.0 original environment and README single-action exercise.

Use the tagged SFL wrapper stack and default entity binding. This is a
finite-observation and action test, with no policy or performance metric.
"""
from functools import cache
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import jax
import numpy as np
import yaml
from kinetix.environment.env import make_kinetix_env_from_name
from kinetix.environment.wrappers import (
    AutoReplayWrapper, DenseRewardWrapper, LogWrapper, UnderspecifiedToGymnaxWrapper,
)
from kinetix.util.saving import load_from_json_file

ROOT = Path("upstream/Kinetix-paper")


def config(path):
    return yaml.safe_load((ROOT/"configs"/path).read_text())


@cache
def environment(fixed):
    cfg = config("env/entity.yaml")
    env = make_kinetix_env_from_name(cfg["env_name"], static_env_params=fixed)
    return LogWrapper(DenseRewardWrapper(UnderspecifiedToGymnaxWrapper(AutoReplayWrapper(env)),
                                         dense_reward_scale=cfg["dense_reward_scale"]))


def inspect(name):
    path = ROOT/"worlds"/(name+".json")
    world, fixed, params = load_from_json_file(path)
    env = environment(fixed)
    key = jax.random.PRNGKey(config("sfl.yaml")["seed"])
    key, sub = jax.random.split(key)
    obs, state = env.reset_to_level(sub, world, params)
    key, sub = jax.random.split(key)
    action = env.action_space(params).sample(sub)
    key, sub = jax.random.split(key)
    after, state, reward, done, info = env.step(sub, state, action, params)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves((obs, after, reward)))
    assert int(state.timestep) == 1
    return dict(sha256=sha256(path.read_bytes()).hexdigest(), action=np.asarray(action).tolist(),
                reward=float(reward), done=bool(done), goal=bool(info["GoalR"]),
                observation_shapes=[list(x.shape) for x in jax.tree.leaves(obs)])


if __name__ == "__main__":
    names = config("eval/eval_all.yaml")["eval_levels"]
    files = {str(p.relative_to(ROOT/"worlds").with_suffix("")) for p in (ROOT/"worlds").rglob("*.json")}
    assert set(names) <= files
    extra = sorted(files - set(names))
    results = {}
    for name in names+extra:
        results[name] = inspect(name)
        print(name, flush=True)
    target = Path("reports/official/paper-worlds.json")
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(dict(
        scope="Kinetix v0.1.0, one sampled action per scene, no training or policy scores",
        commit=Path("locks/kinetix-paper.txt").read_text().split()[1],
        dependencies={k:version(k) for k in ("jax", "jaxlib", "jax2d", "numpy", "gymnax", "flax")},
        seed=config("sfl.yaml")["seed"], source="experiments/sfl.py:170-184 and configs/env/entity.yaml",
        config=config("env/entity.yaml"), official=names, extras=extra, levels=results),
        indent=2, sort_keys=True, allow_nan=False)+"\n")
