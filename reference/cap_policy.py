"""How often does a trained policy win when its commands are cut to a lower cap? Original Kinetix with the training noise of .2, CPU, no training.

PYTHONPATH=.:upstream/Kinetix .venv-kinetix/bin/python -m reference.cap_policy GAMES LEVEL SAVE.npz...     (SAVE: a dense/ save, its averaged policy)
Meant for policies trained with a high cap. Game i gets the same noise under every cap. For levels with motors: all six commands are cut to -cap..cap.
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType

from reference.original import load_from_json_file
from reference.stability_score import act, load

CAPS, NOISE = (1, 1.2, 1.4, 1.6, 3), .2

if __name__ == "__main__":
    n = int(sys.argv[1])
    level, fixed, params = load_from_json_file(sys.argv[2])
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)

    def game(policy, cap, noise):
        def body(c, e):
            state, obs, live, won, t = c
            sent = jnp.clip(jnp.clip(act(policy, obs).reshape(-1), -cap, cap) + NOISE*e, -1, 1)
            obs, state, _, done, info = env.step(jax.random.PRNGKey(0), state, sent, params)
            return (state, obs, live & ~done, won | (live & done & info["GoalR"]), t + live), None
        c, _ = jax.lax.scan(body, (level, env.get_obs(level), True, False, 0), noise)
        return c[3], c[4]

    play = jax.jit(jax.vmap(jax.vmap(game, (None, None, 0)), (None, 0, None)))
    noise = jnp.float32(np.stack([np.random.default_rng(i).normal(size=(params.max_timesteps, 6)) for i in range(n)]))
    for save in sys.argv[3:]:
        won, decisions = map(np.asarray, play(load(save, "actor"), jnp.float32(CAPS), noise))
        print(save, *(f"cap {c}: {w.sum()} of {n}, median {int(np.median(d))} decisions." for c, w, d in zip(CAPS, won, decisions)), flush=True)
