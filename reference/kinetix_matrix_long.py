"""Batched reference episodes. Import only in the locked CPU Kinetix interpreter."""
from functools import cache
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.util.saving import load_from_json_file
import numpy as np

from playgrad.files import read, write
from scripts.kinetix_matrix_policy import HORIZON, schedules, signature


@cache
def runner(fixed):
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT,
                           None, None, fixed, auto_reset=False)

    def episode(initial, commands, params):
        def step(carry, action):
            state, ended = carry
            _, nxt, reward, done, info = env.step(jax.random.PRNGKey(0), state, action, params)
            kept = jax.tree.map(lambda x, y: jnp.where(ended, x, y), state, nxt)
            xy = jnp.concatenate((kept.polygon.position, kept.circle.position))
            return (kept, ended | done), (done & ~ended, info["GoalR"] & ~ended,
                                            jnp.where(ended, 0., reward), xy)
        _, out = jax.lax.scan(step, (initial, jnp.array(False)), commands)
        return out

    return jax.jit(jax.vmap(episode, in_axes=(None, 0, None)))


def run(name, root):
    started = time.monotonic()
    commands = schedules(name)
    stamp = signature(commands)
    path = root/(name+".json")
    trace = path.with_suffix(".npz")
    if path.exists() and read(path).get("actions_sha256") == stamp and trace.exists():
        return
    try:
        state, fixed, params = load_from_json_file(name)
        assert HORIZON == params.max_timesteps
        done, won, reward, xy = jax.device_get(runner(fixed)(state, commands, params))
        if not np.isfinite(reward).all() or not np.isfinite(xy).all() or not (done.sum(1) == 1).all():
            raise ValueError("Nonfinite reference or missing/repeated termination")
        steps = done.argmax(1)+1
        outcome = np.where(won.any(1), 1, np.where(steps < HORIZON, -1, 0))
        movable = np.r_[state.polygon.active & (state.polygon.inverse_mass > 0),
                         state.circle.active & (state.circle.inverse_mass > 0)]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(trace, xy=xy[:, :, movable], reward=reward)
        result = dict(actions_sha256=stamp, steps=steps.tolist(), outcome=outcome.tolist(),
                      version=jax.__version__, score=reward.sum(1).tolist())
    except Exception as exc:
        result = dict(error=repr(exc))
    write(path.with_suffix(".tmp"), result)
    path.with_suffix(".tmp").replace(path)
    print(name, round(time.monotonic()-started, 2), result.get("error", result.get("outcome", []).count(1)), flush=True)


if __name__ == "__main__":
    base = Path(sys.argv[1])
    for name in sys.argv[2:] or read("locks/inventory.json")["kinetix"]:
        run(name, base/"original")
