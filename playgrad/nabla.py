"""NablaPO integration for short state-based control experiments."""
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from nablapo.config.schema import opt
from nablapo.tasks.api import Built, ObsLayout, SamplerSpace, Segment, Task, Term
from playgrad import aim


@dataclass(frozen=True)
class Config:
    family: str = opt("playgrad", "PlayGrad tasks", choices=("playgrad",))
    env: str = opt("aim", "control experiment", choices=("aim", "thrust"), bitwise=True)


class State(NamedTuple):
    index: object
    ep: object
    prev_a: object
    key: object
    scene: object
    residual: object


def free_flight_diagnostic(gap, action):
    """Analytic point-mass targeting test only. Never called by the physical task."""
    strength = jnp.clip((action+1)*.5, 0., 1.)
    return gap - 10*strength*50*51/(2*60**2)


class Control:
    """One decision per trial. The smooth objective is evaluated before click/respawn."""
    wm_state = None
    hazard_thresholds = ()
    max_reward = 1.

    def __init__(self, name):
        self.aim = name == "aim"
        self.action_dim = 2 if self.aim else 1
        self.action_scale = jnp.ones(self.action_dim)
        self.action_origin = jnp.zeros(self.action_dim)
        self.dt = .2 if self.aim else 1/30
        seg = (Segment("angular_error" if self.aim else "horizontal_gap", self.action_dim),)
        self.obs = ObsLayout(seg, 1, (), critic=seg, actor_norm="running")

    def tables(self):
        return {}

    def bind(self, tables):
        return self

    def reset(self, key, start):
        if self.aim:
            scene = aim.reset(jax.random.bits(key))
            residual = aim.error(scene.target, scene.view)
        else:
            # Generated variants only. The h4 reset itself is reserved for evaluation.
            scene = jax.random.uniform(key, (1,), minval=.45, maxval=1.6)
            residual = scene
        return State(start, jnp.int32(0), self.action_origin, key, scene, residual)

    def batch_reset(self, key, n):
        return jax.vmap(self.reset)(jax.random.split(key, n), jnp.arange(n))

    def step(self, s, action):
        if self.aim:
            scene = aim.step(s.scene, action)
            residual = aim.error(s.scene.target, scene.view)
        else:
            residual = free_flight_diagnostic(s.scene, action)
            scene = s.scene
        return State(s.index, s.ep+1, action, s.key, scene, residual)

    def policy_obs(self, state, key=None):
        return state.residual, jnp.empty(0)

    def critic_obs(self, state):
        return state.residual

    def reward(self, prev, state, action):
        r = 1/(1 + 4*jnp.sum(state.residual**2))
        return r, {"alignment": r}

    def terminated(self, state):
        return state.ep >= 1

    def truncated(self, state):
        return jnp.bool_(False)

    def hazard_features(self, state):
        return jnp.empty(0)

    def compact(self, state):
        return state._asdict()

    def restore(self, row):
        return State(**row)


class PlayGradTask(Task):
    name = "playgrad"
    Config = Config
    actor_family = "mlp"
    reward_terms = (Term("alignment"),)

    def build(self, ctx):
        env = Control(self.cfg.env)
        backend = "jax_" + jax.default_backend() if env.aim else "free_flight_diagnostic"
        record = dict(physics={"backend": backend}, env=self.cfg.env)
        return Built(env, SamplerSpace("env", 0), record, tuple(ctx["batch_sizes"]))

    def eval_env(self, env):
        return env
