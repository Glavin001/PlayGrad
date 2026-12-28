"""Public NablaPO task protocol for the native CPU ball-and-edge game.

The callback is forward-only. Use a detached-rollout learner such as the
existing state PPO. A pathwise gradient through MuJoCo is unsupported.
"""

import json
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.config.schema import ConfigError, opt
from nablapo.tasks import registry
from nablapo.tasks.api import Built, ObsLayout, SamplerSpace, Segment, Term

from playgrad.edge import DT, FRICTIONS, HORIZON, STARTS, TASK, Edge
from playgrad.families import digest
from playgrad.nabla import Control, PlayGradTask, State

FAMILY = "playgrad_edge"
SCENARIOS = tuple((start, friction) for start in STARTS for friction in FRICTIONS)
SNAPSHOT_BYTES = 2048


@dataclass(frozen=True)
class Config:
    family: str = opt(FAMILY, "PlayGrad CPU extension")
    env: str = opt(TASK, "Fixed ball-and-edge scenarios", bitwise=True)

    def __post_init__(self):
        if self.family != FAMILY or self.env != TASK:
            raise ConfigError(f"{FAMILY} requires task.env={TASK}")


def pack(level, s):
    # Preserve the exact float64 values and variable-length contacts across
    # JAX calls even when JAX x64 is disabled. Never truncate a large state.
    raw = json.dumps(s, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > SNAPSHOT_BYTES:
        raise ValueError("Edge snapshot exceeds the fixed callback buffer")
    scene = {
        "snapshot": np.frombuffer(raw.ljust(SNAPSHOT_BYTES, b"\0"), np.uint8),
        "event": np.int32(s["event"]),
        "reward": np.float32(s["reward"]),
        "terminated": np.bool_(s["terminated"]),
        "truncated": np.bool_(s["truncated"]),
        "contacts": np.int32(len(s["contacts"])),
        "step": np.int32(s["step"]),
    }
    obs = np.array([*s["q"], *s["v"], level.start == "blocked", FRICTIONS[level.friction]], np.float32)
    return scene, obs


def unpack(payload):
    return json.loads(np.asarray(payload, np.uint8).tobytes().rstrip(b"\0"))


class EdgeControl(Control):
    action_dim = 1
    dt = DT

    def __init__(self):
        self.action_origin = jnp.zeros(1, jnp.float32)
        self.action_scale = jnp.ones(1, jnp.float32)
        self.levels = [Edge(*scenario) for scenario in SCENARIOS]
        initial = [pack(level, level.reset()) for level in self.levels]
        self.pool = jax.tree.map(lambda *xs: jnp.stack(xs), *initial)
        self.result = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), initial[0])
        segments = (Segment("pose", 6), Segment("velocity", 6), Segment("blocker_and_friction", 2))
        self.obs = ObsLayout(segments, 1, (), critic=segments, actor_norm="running")

    def reset(self, key, start):
        idx = jnp.int32(start) % len(self.levels)
        scene, obs = jax.tree.map(lambda v: v[idx], self.pool)
        return State(idx, jnp.int32(0), self.action_origin, key, scene, obs)

    def _tick(self, index, payload, push):
        level = self.levels[int(index)]
        s = unpack(payload)
        if not s["terminated"] and not s["truncated"]:
            s = level.step(s, float(push))
        return pack(level, s)

    def step(self, state, action):
        applied = jnp.clip(action, -1.0, 1.0)
        scene, obs = jax.pure_callback(
            self._tick,
            self.result,
            state.index,
            state.scene["snapshot"],
            applied[0],
            vmap_method="sequential",
        )
        ended = self.terminated(state) | self.truncated(state)
        return State(
            state.index, scene["step"], jnp.where(ended, state.prev_a, applied), state.key, scene, obs
        )

    def reward(self, prev, state, action):
        reward = jnp.where(self.terminated(prev) | self.truncated(prev), 0.0, state.scene["reward"])
        return reward, {"crossing": reward}

    def terminated(self, state):
        return state.scene["terminated"]

    def truncated(self, state):
        return state.scene["truncated"]


class EdgeTask(PlayGradTask):
    name = FAMILY
    Config = Config
    reward_terms = (Term("crossing"),)

    def build(self, ctx):
        if jax.default_backend() != "cpu":
            raise RuntimeError("The MuJoCo callback is CPU-only")
        env = EdgeControl()
        record = {
            "physics": {
                "backend": "mujoco_cpu",
                "model_sha256": [digest(level.xml) for level in env.levels],
            },
            "scenarios": SCENARIOS,
            "env": self.cfg.env,
            "objective": "native crossing",
            "episode_limit": HORIZON,
            "dt": DT,
            "physics_gradient": False,
        }
        return Built(env, SamplerSpace("pool", len(SCENARIOS)), record, tuple(ctx["batch_sizes"]))


def register():
    """Register once in this process using NablaPO's documented public registry."""
    if FAMILY not in registry.names():
        registry.register(FAMILY, EdgeTask)
    if registry.get(FAMILY) is not EdgeTask:
        raise ValueError(f"{FAMILY} is owned by a different extension")
