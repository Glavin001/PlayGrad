"""A Kinetix plant for the stock NablaPO BenchTask and BenchEnv interfaces."""

import math
from dataclasses import dataclass

import jax
import numpy as np
from nablaengine.envs.env import TaskState
from nablapo.config.schema import opt
from nablapo.tasks import registry
from nablapo.tasks.api import Built, SamplerSpace
from nablapo.tasks.bench.config import BenchConfig
from nablapo.tasks.bench.env import BenchEnv
from nablapo.tasks.bench.task import BenchTask

from playgrad.official_bridge import OfficialControl

FAMILY = "playgrad_kinetix_bridge"
SCENE = "s/h4_thrust_aim"


@dataclass(frozen=True)
class Config(BenchConfig):
    # Config resolution validates the file value before applying task.family.
    family: str = opt(
        FAMILY,
        "Stock bench interface for the Kinetix CPU diagnostic",
        choices=("bench", FAMILY),
    )


class Plant:
    """TaskState carries the complete bridge state, including warm-start impulses."""

    def __init__(self, engine=None, scene=SCENE):
        if engine is None:
            from playgrad.planar import PlanarLevel
            from scripts.planar_probe import diagnostic

            engine = diagnostic(PlanarLevel(scene))
        self.bridge = bridge = OfficialControl(engine, live_state=True)
        self.obs_dim = bridge.obs.hist_dim
        self.nu = bridge.action_dim
        self.control_dt = bridge.dt
        self.time_limit = bridge.limit
        # Keep the original declared box. Negative thrust clips inside Kinetix.
        self.action_high = np.ones(self.nu, np.float32)
        self.action_low = -self.action_high
        # A dynamic endpoint can move at most the diagonal of the
        # clipped square. The separation of any pair lies in an interval
        # no wider than this, even if one endpoint is fixed outside it.
        level = bridge.level
        if not level.goal_pairs:
            raise ValueError("Expected at least one goal pair")
        p = level.params
        moving = sum(any(i in level.slots for i in pair) for pair in level.goal_pairs)
        self.max_reward = 1 + moving * 2 * math.sqrt(2) * p["clip_position"] * abs(
            p["dense_reward_scale"]
        )

    def pack(self, state):
        aux = self.bridge.compact(state)
        scene = aux["scene"]
        del aux["ep"]
        return TaskState(
            scene.pop("q"), scene.pop("v"), scene.pop("warm"), scene.pop("step"), aux
        )

    def unpack(self, ts):
        scene = {
            **ts.aux["scene"],
            "q": ts.qpos,
            "v": ts.qvel,
            "warm": ts.warm,
            "step": ts.t,
        }
        return self.bridge.restore({**ts.aux, "ep": ts.t, "scene": scene})

    def reset(self, key, n):
        return self.pack(self.bridge.batch_reset(key, n))

    def obs(self, ts):
        return jax.vmap(self.bridge.critic_obs)(self.unpack(ts))

    def step(self, ts, action):
        return self.pack(self.bridge.batch_step(self.unpack(ts), action))

    def reward(self, ts, action, prev):
        return jax.vmap(self.bridge.reward)(self.unpack(prev), self.unpack(ts), action)

    def terminated(self, ts):
        return self.bridge.terminated(self.unpack(ts))


class CanonicalEnv(BenchEnv):
    def with_age(self, state, ages):
        # The generic 1,000-step cap exceeds the native 256-step horizon.
        # Native reset starts at zero. Keep the simulator and timeout in sync.
        return state

    def truncated(self, state):
        return super().truncated(state) & ~self.terminated(state)


class KinetixTask(BenchTask):
    name = FAMILY
    Config = Config

    def make_task(self):
        c = self.cfg
        if c.family != FAMILY or c.integrator or c.refine or c.iterations:
            raise ValueError("Expected a canonical CPU probe without engine overrides")
        if jax.default_backend() != "cpu":
            raise RuntimeError("The probe is CPU only")
        return Plant(scene=c.env)

    def make_env(self, lib=None, eval_mode=False):
        return CanonicalEnv(self.make_task(), self.cfg)

    def build(self, ctx):
        env = self.make_env()
        record = {
            "physics": {"backend": "cpu_planar_diagnostic"},
            "env": self.cfg.env,
            "obs_dim": env.obs_dim,
            "action_dim": env.nu,
            "max_reward": env.max_reward,
        }
        return Built(env, SamplerSpace("env", 0), record, tuple(ctx["batch_sizes"]))


def register():
    if FAMILY not in registry.names():
        registry.register(FAMILY, KinetixTask)
    if registry.get(FAMILY) is not KinetixTask:
        raise RuntimeError("Conflicting task registration")
