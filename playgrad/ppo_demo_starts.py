"""EXPERIMENTAL. Kinetix's PPO in NablaEngine, where half of the training episodes start along a hand-written controller's winning run.

The starts are those of NablaPO's arm `demo-starts`: the same table (`transfer.demo`), the same half, the same clock. PPO, its settings, the level, the physics and
the reward are those of `native_ppo`. That bridge accepts nine levels. The level given here is added for this call only.
"""
from unittest.mock import patch

import jax
import jax.numpy as jnp

from playgrad import native_ppo_bridge, transfer
from scripts import kinetix_family_ppo


class DemoStartGym(native_ppo_bridge.NativeGym):
    def __init__(self, bridge, params, static):
        super().__init__(bridge, params, static)
        self.demo = {k: jnp.asarray(v) for k, v in transfer.demo(bridge.level.level_id).items()}

    def reset(self, key, env_params=None, override_reset_state=None):
        _, state = super().reset(key, env_params, override_reset_state)
        k1, k2 = jax.random.split(jax.random.fold_in(key, 1))
        row, use = jax.random.randint(k1, (), 0, len(self.demo["step"])), jax.random.bernoulli(k2, .5)
        scene = state.scene._replace(**{k: jnp.where(use, x[row], getattr(state.scene, k)) for k, x in self.demo.items()})
        state = state._replace(ep=scene.step, scene=scene)
        return self.bridge.observe(state), state


def native_ppo(level):
    levels = (level,)
    with (patch.object(kinetix_family_ppo, "LEVELS", levels), patch.object(native_ppo_bridge, "LEVELS", levels),
          patch.object(native_ppo_bridge, "NativeGym", DemoStartGym)):
        return native_ppo_bridge.native_ppo(level)
