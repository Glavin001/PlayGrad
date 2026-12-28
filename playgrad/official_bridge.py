"""Canonical Kinetix continuous TaskEnv for NablaPO. No learner or simulator fallback.

A PlanarStepper supports every mode. A contacts-packed Engine supports flat
or padded inputs. The two gradient modes differ only in what can cross
a decision boundary. The default follows Kinetix's public step. Explicitly
set live_state=True to propagate BPTT through the planar state and renderer.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core.tree import tree_where
from nablapo.tasks.api import ObsLayout, Segment

from .observations import MODES, initial_contacts, make_observer


class State(NamedTuple):
    index: object
    ep: object
    prev_a: object
    key: object
    scene: object
    pairs: object
    invalid: object


def bound_actions(level, action, auto=None):
    """Inspect all per-device requests including dormant slots, as in Kinetix.

    The physical engine takes the six original channels directly. Feeding
    clipped values back into Level.controls would clip twice in the VJP.
    """
    if action.shape[-1] != 6:
        raise ValueError("Expected four motor and two thruster bindings")
    s = level.scene["env_state"]
    motors = jnp.int32([j["motor_binding"] for j in s["joint"]])
    thrust = jnp.int32([t["thruster_binding"] for t in s["thruster"]])
    if auto is None:
        auto = jnp.asarray([j.get("motor_auto", False) for j in s["joint"]], bool)
    m = jnp.clip(action[..., :4][..., motors], -1, 1)
    t = jnp.clip(action[..., 4:][..., thrust], 0, 1)
    return jnp.concatenate([jnp.where(auto, 1.0, m), t], axis=-1)


def last_pairs(level, tape):
    """Union the two manifold slots of each polygon pair in the final substep."""
    a, b = level.pairs.T
    n = len(level.bodies)
    matrix = (
        jnp.zeros((len(tape), n, n), jnp.int32)
        .at[:, a, b]
        .max(tape[:, -1].astype(jnp.int32))
    )
    return (matrix | matrix.swapaxes(-1, -2)) != 0


class OfficialControl:
    action_dim = 6
    hazard_thresholds = ()
    max_reward = None  # the native dense increment can lift a score above one
    wm_state = None

    def __init__(self, engine, mode="symbolic_flat", *, live_state=False):
        if mode not in MODES:
            raise ValueError(f"Expected one of {MODES}")
        self.engine = engine
        self.level = level = engine.level
        self.mode = mode
        self.manifolds = hasattr(level, "pairs")
        if mode == "symbolic_entity" and not self.manifolds:
            raise ValueError(
                "Entity observations require a PlanarStepper manifold tape"
            )
        self.live_state = live_state
        if (
            level.fixed["num_motor_bindings"],
            level.fixed["num_thruster_bindings"],
        ) != (4, 2):
            raise ValueError("Only four motor and two thrust channels supported")
        self.action_scale = jnp.ones(6)
        self.action_origin = jnp.zeros(6)
        self.dt = level.params["dt"] * level.fixed["frame_skip"]
        self.limit = level.params["max_timesteps"]
        self.initial = jax.tree.map(lambda x: x[0], engine.reset(1))
        self.contacts = jnp.asarray(initial_contacts(level))
        self.renderer = make_observer(level, mode)
        shape = jax.eval_shape(
            self.renderer, self.initial.q, self.initial.v, self.contacts
        )
        fields = shape._asdict() if mode == "symbolic_entity" else {mode: shape}
        self.shapes = {k: v.shape for k, v in fields.items()}
        segments = tuple(Segment(k, int(np.prod(v.shape))) for k, v in fields.items())
        self.obs = ObsLayout(segments, 1, (), critic=segments)

    def tables(self):
        return {}

    def bind(self, tables):
        return self

    def reset(self, key, start):
        return State(
            start,
            self.initial.step,
            self.action_origin,
            key,
            self.initial,
            self.contacts if self.manifolds else None,
            jnp.bool_(False),
        )

    def batch_reset(self, key, n):
        return jax.vmap(self.reset)(jax.random.split(key, n), jnp.arange(n))

    def with_age(self, state, ages):
        return state

    def observe(self, state):
        """Native shape and dtype, including bool masks and int entity indices."""
        # Only the entity renderer consumes the contact mask.
        mask = state.pairs if self.manifolds else self.contacts
        return self.renderer(state.scene.q, state.scene.v, mask)

    def policy_obs(self, state, key=None):
        values = jax.tree.leaves(self.observe(state))
        vector = jnp.concatenate([jnp.ravel(x).astype(jnp.float32) for x in values])
        return vector, jnp.empty((0,), jnp.float32)

    def critic_obs(self, state):
        return self.policy_obs(state)[0]

    def terminated(self, state):
        return (state.scene.event != 0) | state.invalid

    def truncated(self, state):
        return (state.ep >= self.limit) & ~self.terminated(state)

    def batch_step(self, state, action):
        ended = self.terminated(state) | self.truncated(state)
        if self.manifolds:
            scene, tape = self.engine.trace_step(state.scene, action)
            pairs = last_pairs(self.level, tape)
        else:
            scene = self.engine.step(state.scene, action)
            pairs = None
        invalid = jnp.zeros_like(ended)
        for x in scene:
            invalid |= jnp.isnan(x.reshape(len(ended), -1)).any(axis=1)
        # Preserve the discrete event if the dense increment is non-finite.
        r = jnp.where(jnp.isfinite(scene.reward), scene.reward, scene.event)
        scene = scene._replace(
            distance=jnp.where(invalid, -1.0, scene.distance),
            reward=r,
            score=state.scene.score + r,
        )
        if not self.live_state:
            # Upstream detaches EnvState and obs, but returns reward separately.
            scene = jax.lax.stop_gradient(scene)._replace(reward=r)
        nxt = State(
            state.index,
            scene.step,
            action,
            state.key,
            scene,
            pairs,
            invalid,
        )
        return tree_where(ended, state, nxt)

    def step(self, state, action):
        batch = self.batch_step(jax.tree.map(lambda x: x[None], state), action[None])
        return jax.tree.map(lambda x: x[0], batch)

    def reward(self, prev, state, action):
        r = jnp.where(
            self.terminated(prev) | self.truncated(prev), 0.0, state.scene.reward
        )
        return r, {"native": r}

    def hazard_features(self, state):
        return jnp.empty((0,), jnp.float32)

    def compact(self, state):
        return {**state._asdict(), "scene": state.scene._asdict()}

    def restore(self, row):
        return State(**{**row, "scene": type(self.initial)(**row["scene"])})
