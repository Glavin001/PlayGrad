"""Adapt a registered vector TaskEnv to the existing single-task CPU PPO collector."""

import jax
import jax.numpy as jnp
import numpy as np

from playgrad import mixed


class TaskLane:
    """Single-task PPO lane for normalized commands and explicit event telemetry.

    The TaskEnv supplies a vector pair via policy_obs, the applied vector via
    prev_a and scalar event and contacts counts in the scene dictionary.
    """

    # One stratum in level_epoch.batch_for_level. Only the real task ID is
    # recorded in the policy metadata. The collector index stays out of obs.
    task = 0

    def __init__(self, env, start, key):
        self.env = env
        self.start = start
        self.key = key
        if not 0 < env.action_dim <= mixed.SPEC.action_dim:
            raise ValueError("Unsupported action layout")
        self.mask = np.arange(mixed.SPEC.action_dim) < env.action_dim
        self.reset()

    def reset(self):
        self.key, key = jax.random.split(self.key)
        self.state = self.env.reset(key, self.start)
        self.steps = 0

    def obs(self):
        history, goal = self.env.policy_obs(self.state, self.state.key)
        x = np.concatenate((history, goal)).astype(np.float32)
        if x.ndim != 1 or x.size > mixed.WIDTH or not np.isfinite(x).all():
            raise ValueError("Invalid observation for the shared state learner")
        return np.pad(x, (0, mixed.WIDTH - x.size))

    @staticmethod
    @jax.jit(static_argnums=0)
    def transition(env, state, command):
        after = env.step(state, command)
        reward, _ = env.reward(state, after, command)
        return after, reward, env.terminated(after), env.truncated(after)

    def advance(self, latent):
        command = jnp.asarray(latent[self.mask], jnp.float32)
        self.state, reward, term, trunc = self.transition(self.env, self.state, command)
        self.steps += 1
        scene = self.state.scene
        result = (
            self.obs(),
            float(reward),
            int(scene["event"]),
            bool(term),
            bool(trunc),
            np.asarray(self.state.prev_a),
            int(scene["contacts"]),
        )
        if term or trunc:
            self.reset()
        return result
