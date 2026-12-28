"""Single-level Kinetix PPO with transfer.py's six-control NablaEngine plant.

Use native_ppo(level).initialize() to get a rollout-update function and the
upstream RunnerState. Caller owns checkpointing and separately runs original
scoring in the pinned Kinetix environment. No CPU fallback or W&B session.
"""

from dataclasses import dataclass
from functools import partial
from types import FunctionType
from unittest.mock import patch

import jax
import jax.numpy as jnp
import nablaengine

from playgrad import transfer
from playgrad.files import sha
from playgrad.observations import record
from scripts.kinetix_family_ppo import LEVELS

TRAINER_SHA256 = "26a4702b49547976b7bc0c43d55441031c74eb97b21949fdebd5464e8f14d9e1"


def flax_trace_api():
    """Flax 0.12.6 calls this JAX function from its pre-0.12 location."""
    from flax.core import tracers
    from jax.extend.core import get_opaque_trace_state

    return patch.object(
        tracers, "current_trace", partial(get_opaque_trace_state, convention="flax")
    )


def _batch_call(bridge):
    # The original trainer vmaps one Gym step. NablaEngine's FFI primitive
    # consumes a whole batch and has no per-world JAX batching rule.
    @jax.custom_batching.custom_vmap
    def call(state, action):
        return bridge.step(state, action)

    @call.def_vmap
    def batched(n, mapped, state, action):
        def expand(x, flag):
            return x if flag else jnp.broadcast_to(x, (n, *x.shape))

        states, actions = jax.tree.map(expand, (state, action), tuple(mapped))
        result = bridge.batch_step(states, actions)
        return result, jax.tree.map(lambda _: True, result)

    return call


class NativeGym:
    """Gymnax contract underneath Kinetix's original LogWrapper."""

    def __init__(self, bridge, params, static):
        from kinetix.environment.spaces import ContinuousActions

        self.bridge = bridge
        self.static_env_params = static
        self.action_space = ContinuousActions(params, static).action_space
        self._step = _batch_call(bridge)

    def reset(self, key, env_params=None, override_reset_state=None):
        if override_reset_state is not None:
            raise ValueError(
                "Only a canonical single-level training reset is supported"
            )
        state = self.bridge.reset(key, jnp.int32(0))
        return self.bridge.observe(state), state

    def step(self, key, state, action, env_params=None, override_reset_state=None):
        _, reset_key = jax.random.split(key)
        after = self._step(state, action)
        done = self.bridge.terminated(after) | self.bridge.truncated(after)
        reward = self.bridge.reward(state, after, action)[0]
        # distance is the plant's next-step memory (-1 on a terminal frame).
        info = {"GoalR": after.scene.event > 0, "distance": after.scene.distance}
        _, reset = self.reset(reset_key, env_params, override_reset_state)
        # Preserve terminal reward and event, while handing PPO the reset state.
        current = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), reset, after)
        return self.bridge.observe(current), current, reward, done, info


def _fixed_mask(level, static):
    from kinetix.data import get_valid_action_mask

    # These fields are invariant across states of one authored scene.
    data = level.scene["env_state"]

    def field(rows, key):
        return jnp.asarray([[obj[key] for obj in data[rows]]])

    state = record(
        motor_bindings=field("joint", "motor_binding"),
        thruster_bindings=field("thruster", "thruster_binding"),
        joint=record(
            active=field("joint", "active"),
            is_fixed_joint=field("joint", "is_fixed_joint"),
        ),
        thruster=record(active=field("thruster", "active")),
    )
    return get_valid_action_mask(state, static, jnp.zeros((1, 6)))[0]


@dataclass
class Training:
    config: dict
    params: object
    static: object
    gym: object
    mask: object

    def initialize(self):
        from experiments import ppo

        from reference.kinetix_family_ppo import gaussian_metrics

        # Original Jax2D evaluation belongs to the independent JAX 0.9 runtime.
        # Skip setup of unused eval datasets. Keep all named PPO computations
        # in the release's own function and avoid changing any module globals.
        source = ppo.make_train
        scope = dict(
            source.__globals__,
            make_env=lambda *_: self.gym,
            make_reset_fn_from_config=lambda *_: None,
            load_evaluation_levels=lambda _: (None, self.static),
            get_valid_action_mask=lambda state, static, a: jnp.broadcast_to(
                self.mask, a.shape
            ),
            get_randomly_sampled_eval_levels=lambda *_: None,
        )
        trainer = FunctionType(
            source.__code__, scope, source.__name__, source.__defaults__
        )
        rng = jax.random.split(jax.random.PRNGKey(self.config["seed"]))[1]
        cfg = dict(self.config, use_wandb=False)
        train = trainer(
            cfg, self.params, self.static, return_update_step_and_init_state=True
        )
        with flax_trace_api():
            step, initial = train(rng)

        @jax.jit
        def update(state, unused=None):
            with flax_trace_api(), gaussian_metrics():
                nxt, metrics = step(state, unused)
            if self.config["use_wandb"]:
                # ppo.py:528 consumes a key on every logged update, even if
                # evaluation is not due. Restore that split per device.
                nxt = nxt._replace(rng=after_logging(nxt.rng))
            return nxt, metrics

        return update, initial


def after_logging(keys):
    return jax.vmap(lambda key: jax.random.split(key)[0])(keys)


def _connect(bridge):
    from experiments import ppo
    from kinetix.environment.wrappers import LogWrapper

    from reference.kinetix_family_ppo import make_config

    if sha(ppo.__file__) != TRAINER_SHA256:
        raise RuntimeError("Unexpected Kinetix trainer")
    level = bridge.level
    cfg, params, static = make_config(level.level_id, "matched")
    if (
        cfg["train_levels_list"] != [level.level_id + ".json"]
        or cfg["train_level_mode"] != "list"
        or cfg["dummy_env"]
        or params.dense_reward_scale != level.params["dense_reward_scale"]
        or params.max_timesteps != bridge.limit
        or params.dt * static.frame_skip != bridge.dt
        or cfg["observation_type"].name != "SYMBOLIC_FLAT"
        or cfg["action_type"].name != "CONTINUOUS"
        or bridge.mode != "symbolic_flat"
        or bridge.action_dim != 6
        or cfg["load_from_checkpoint"] is not None
    ):
        raise ValueError("Unexpected training observation, control, reward or reset")
    return Training(
        cfg,
        params,
        static,
        LogWrapper(NativeGym(bridge, params, static)),
        _fixed_mask(level, static),
    )


def native_ppo(level):
    """Construct a matched single-level trainer using the actual CUDA transfer plant."""
    if level not in LEVELS:
        raise ValueError("Expected an approved L scene")
    if nablaengine.__version__ != "1.0.5" or jax.__version__ != "0.12.0.1":
        raise RuntimeError("Use transfer's NablaEngine 1.0.5 and JAX 0.12.0.1")
    task = transfer.EngineTask(transfer.TransferConfig(env=level))
    return _connect(task.make_task().bridge)
