"""EXPERIMENTAL. Kinetix's PPO in NablaEngine with the random pushes of NablaPO's arm `uncapped-noise-spread-tries`.

The pushes are those of `transfer.LongTriesEnv`, drawn by its own code: in half of the training games, half of the stretches of 40 decisions
play one random command instead of the learner's. PPO, its settings, the level, the physics and the reward are those of `native_ppo`.
PPO still learns from its own command in a replaced stretch. That command changed nothing, so it adds noise to the update and no bias.
NablaPO gets no slope there. Games are not spread out over time, as PPO never had that. Scores never use the pushes.
"""
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import jax
import jax.numpy as jnp

from playgrad import native_ppo_bridge
from playgrad.transfer import LongTriesEnv
from scripts import kinetix_family_ppo


class TrialState(NamedTuple):
    game: object  # the state of the plain task
    trial: object  # 0: a normal game


class TriesGym(native_ppo_bridge.NativeGym):
    def draw(self, key):
        k1, k2 = jax.random.split(jax.random.fold_in(key, 2))
        return jnp.where(jax.random.bernoulli(k1), jax.random.randint(k2, (), 1, 2**30), 0)

    def reset(self, key, env_params=None, override_reset_state=None):
        obs, game = super().reset(key, env_params, override_reset_state)
        return obs, TrialState(game, self.draw(key))

    def tried(self, state):
        """(replaced or not, the random command) of one game at this moment, from the code that NablaPO's pushes use"""
        env = SimpleNamespace(nu=self.bridge.action_dim, hold=lambda trial: LongTriesEnv.HOLD)
        ts = SimpleNamespace(aux={"trial": state.trial[None]}, t=state.game.ep[None])
        use, command = LongTriesEnv.tried(env, SimpleNamespace(ts=ts))
        return use[0], command[0]

    def step(self, key, state, action, env_params=None, override_reset_state=None):
        use, command = self.tried(state)
        # The parent resets through self.reset, which here returns a TrialState. Its own version is called instead.
        plain = PlainReset(self)
        obs, game, reward, done, info = native_ppo_bridge.NativeGym.step(
            plain, key, state.game, jnp.where(use, command.astype(action.dtype), action), env_params, override_reset_state)
        return obs, TrialState(game, jnp.where(done, self.draw(key), state.trial)), reward, done, info


class PlainReset:
    """The same task, with the plain task's reset."""

    def __init__(self, gym):
        self.bridge, self._step = gym.bridge, gym._step
        self.reset = lambda *a: native_ppo_bridge.NativeGym.reset(gym, *a)


def native_ppo(level):
    levels = (level,)
    with (patch.object(kinetix_family_ppo, "LEVELS", levels), patch.object(native_ppo_bridge, "LEVELS", levels),
          patch.object(native_ppo_bridge, "NativeGym", TriesGym)):
        return native_ppo_bridge.native_ppo(level)
