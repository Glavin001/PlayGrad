"""Run the released NablaPO benchmark learner with full NablaEngine Kinetix dynamics."""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import jax
import jax.numpy as jnp
import nablaengine
import numpy as np
from nablapo.config import resolve
from nablapo.config.schema import opt
from nablapo.tasks import registry
from nablapo.tasks.api import Built, SamplerSpace
from nablapo.tasks.bench.config import BenchConfig
from nablapo.tasks.bench.task import BenchTask

from playgrad.engine import Engine
from playgrad.levels import Level
from playgrad.official_bridge_task import CanonicalEnv, Plant
from scripts.official_nabla import CONFIG, ROOT, recipe, require

FAMILY = "playgrad_kinetix_engine"
DISK_FAMILY = "playgrad_kinetix_free_disk"
CENTERED_FAMILY = "playgrad_kinetix_centered"
DEMO_FAMILY = "playgrad_kinetix_demo_starts"
THRUSTER_FAMILY = "playgrad_kinetix_thruster_slope"
SPREAD_FAMILY = "playgrad_kinetix_spread_starts"
TRIES_FAMILY = "playgrad_kinetix_long_tries"
MIXED_FAMILY = "playgrad_kinetix_mixed_tries"
INITIAL_SCENES = ("s/h4_thrust_aim", "s/h2_one_wheel_car", "m/arm_left", "l/h16_thruster_goal")
FAMILY_SCENES = ("l/h4_cartpole", "l/mjc_hopper", "l/mjc_walker", "l/mjc_half_cheetah",
                 "l/hard_cartpole_thrust", "l/hard_cartpole_wheels", "l/mjc_hopper_easy",
                 "l/mjc_walker_easy", "l/mjc_half_cheetah_easy")
# The levels where the paper's PPO does worst (docs/paper-ppo.json), without those that a loader bug played at the wrong gravity then
STRUGGLE_SCENES = ("l/h2_car_ramp", "l/h6_lorry", "l/lever_puzzle", "l/rail", "l/grasp_hard", "s/h9_explode_then_thrust_over",
                   "l/car_swing_around", "l/h15_swing_up", "l/car_launch")
# One thruster must go off and on again, nothing has to move away from the goal first, and the paper's PPO needs about 80M decisions
THRUSTER_SCENES = ("m/h16_thrustcontrol_right",)
SCENES = INITIAL_SCENES + FAMILY_SCENES + STRUGGLE_SCENES + THRUSTER_SCENES


@dataclass(frozen=True)
class TransferConfig(BenchConfig):
    family: str = opt(FAMILY, "Kinetix continuous controls with NablaEngine", choices=("bench", FAMILY, DISK_FAMILY, CENTERED_FAMILY, DEMO_FAMILY, THRUSTER_FAMILY,
                                                                                          SPREAD_FAMILY, TRIES_FAMILY, MIXED_FAMILY))


class EngineTask(BenchTask):
    name = FAMILY
    Config = TransferConfig
    level = staticmethod(Level)

    @cached_property
    def physics(self):
        c = self.cfg
        require(c.family == self.name and c.env in SCENES and not (c.integrator or c.refine or c.iterations),
                "unexpected scene or simulator override")
        require(nablaengine.__version__ == "1.0.5", "expected benchmark engine")
        level = self.level(c.env)
        return Engine(level.model, level.scene, level.reset())

    def make_task(self):
        return Plant(engine=self.physics)

    def make_env(self, lib=None, eval_mode=False):
        return CanonicalEnv(self.make_task(), self.cfg)

    def build(self, ctx):
        env = self.make_env()
        info = self.physics.info
        record = dict(physics=dict(backend="engine", engine=info["engine"], version=nablaengine.__version__,
                                   key=info["key"], built=info["built"]),
                      env=self.cfg.env, obs_dim=env.obs_dim, action_dim=env.nu,
                      observation="symbolic_flat", actions="continuous", live_state=True)
        return Built(env, SamplerSpace("env", 0), record, tuple(ctx["batch_sizes"]))


class FreeDiskTask(EngineTask):
    """Same task and learner, with the exact model verified by the paired H4 replay."""
    name = DISK_FAMILY

    @staticmethod
    def level(task):
        from playgrad.boundary import boundary_model
        require(task == SCENES[0], "Only H4 has paired NVIDIA evidence")
        return boundary_model(task)


class CenteredEnv(CanonicalEnv):
    """The same observation minus its value at the start of the episode, so an input that never changes is exactly 0.

    Rounding keeps 0, so the released learner acts on and fits the same numbers. Nothing is lost: `raw_mean` moves the
    subtraction into a trained actor's normalizer, and that actor takes the original observation.
    """

    def __init__(self, task, cfg):
        super().__init__(task, cfg)
        self.reference = task.obs(task.reset(jax.random.PRNGKey(0), 1))[0]

    def policy_obs(self, state, key=None):
        o, goal = super().policy_obs(state, key)
        return o - self.reference, goal

    def critic_obs(self, state):
        return super().critic_obs(state) - self.reference


class CenteredTask(EngineTask):
    """EXPERIMENTAL. One change from EngineTask: centered observations. The learner is untouched."""
    name = CENTERED_FAMILY

    def make_env(self, lib=None, eval_mode=False):
        return CenteredEnv(self.make_task(), self.cfg)


def demo(scene):
    """Every state before the win of the hand-written controller in solutions/, from the normal start, in PlayGrad's MuJoCo version."""
    from types import SimpleNamespace

    from solutions.run import Layout, controller
    level, layout, code = Level(scene), Layout(scene), controller(scene)
    p, memory, state, states = SimpleNamespace(**code.PARAMS), {}, level.reset(), []
    q = np.array([[*b["position"], b["rotation"]] for b in level.bodies], float)
    v, slots = np.zeros_like(q), list(level.slots)
    while not (state["terminated"] or state["truncated"]):
        states.append(state)
        q[slots], v[slots] = np.reshape(state["q"], (-1, 3)), np.reshape(state["v"], (-1, 3))
        u = np.asarray(code.act(len(states) - 1, q.copy(), v.copy(), layout, memory, p), float)
        state = level.step(state, np.clip(u, [-1] * 4 + [0] * 2, 1) * layout.used)
    require(state["event"] == 1, "the controller must win from the normal start")
    return {k: np.array([s[k] for s in states], np.int32 if k == "step" else np.float32) for k in ("q", "v", "warm", "step", "distance", "score")}


class DemoStartEnv(CanonicalEnv):
    """Half of the training episodes start at a random moment of the controller's winning run, with that moment's clock. The rest start normally."""

    def __init__(self, task, cfg):
        super().__init__(task, cfg)
        self.demo = {k: jnp.asarray(v) for k, v in demo(cfg.env).items()}

    def batch_reset(self, key, n):
        state = super().batch_reset(key, n)
        k1, k2 = jax.random.split(jax.random.fold_in(key, 1))
        row = jax.random.randint(k1, (n,), 0, len(self.demo["step"]))
        use = jax.random.bernoulli(k2, .5, (n,))
        pick = lambda k, x: jnp.where(use.reshape(-1, *[1] * (x.ndim - 1)), self.demo[k][row], x)  # noqa: E731
        ts = state.ts
        scene = {**ts.aux["scene"], **{k: pick(k, ts.aux["scene"][k]) for k in ("distance", "score")}}
        return state._replace(ts=ts._replace(qpos=pick("q", ts.qpos), qvel=pick("v", ts.qvel), warm=pick("warm", ts.warm), t=pick("step", ts.t),
                                             aux={**ts.aux, "scene": scene}))


class DemoStartTask(EngineTask):
    """EXPERIMENTAL. One change from EngineTask: where training episodes start. Level, physics, reward and learner are untouched.
    It gives the learner a hint that plain PPO does not get, so its results never count as a win over PPO."""
    name = DEMO_FAMILY

    def make_env(self, lib=None, eval_mode=False):
        return (CanonicalEnv if eval_mode else DemoStartEnv)(self.make_task(), self.cfg)


@jax.custom_vjp
def thruster_floor(a):
    """At least 1e-4, with the slope of a thruster that just turns on. NablaPO's own `soft_clamp` does the same at -1 and 1."""
    return jnp.maximum(a, 1e-4)


thruster_floor.defvjp(lambda a: (thruster_floor(a), None), lambda _, g: (g,))


class ThrusterSlopeEnv(CanonicalEnv):
    """A thruster takes 0 to 1 and is off below. The learner repairs the slope of a command beyond -1 and 1 only, so a thruster
    that is off has slope 0 and hardly comes back. Here the command of a thruster that is off gets the slope it has when it turns on."""

    def applied(self, action):
        a = super().applied(action)
        motors = self.task.motors
        return jnp.concatenate([a[..., :motors], thruster_floor(a[..., motors:])], -1)


class ThrusterSlopeTask(EngineTask):
    """EXPERIMENTAL. One change from EngineTask: the slope of thrusters that are off. Level, reward and learner are untouched.
    An off thruster pushes with 1e-4 of its power in training. Scores are from the original game, where it is off."""
    name = THRUSTER_FAMILY

    def make_env(self, lib=None, eval_mode=False):
        env = ThrusterSlopeEnv(self.make_task(), self.cfg)
        env.task.motors = self.physics.level.fixed["num_motor_bindings"]
        return env


class SpreadStartEnv(CanonicalEnv):
    """At the start of training each game gets a random age, so the games do not all end together. NablaPO does this for every task.
    It draws ages for 1,000 decisions, a Kinetix game has 256, so CanonicalEnv leaves them out and all games run in step."""

    def with_age(self, state, ages):
        limit = self.task.decisions
        return state._replace(ts=state.ts._replace(t=(ages % limit).astype(state.ts.t.dtype)))


class SpreadStartTask(EngineTask):
    """EXPERIMENTAL. One change from EngineTask: the first game of each row is shorter by a random number of decisions. Every game starts
    from the normal state. Level, physics, reward and learner are untouched, and no hint is given."""
    name = SPREAD_FAMILY

    def make_env(self, lib=None, eval_mode=False):
        env = SpreadStartEnv(self.make_task(), self.cfg)
        env.task.decisions = self.physics.level.params["max_timesteps"]
        return env


class TrialPlant(Plant):
    """The game state also carries a trial number. Physics, observation and reward never see it."""

    def unpack(self, ts):
        return super().unpack(ts._replace(aux={k: v for k, v in ts.aux.items() if k != "trial"}))

    def step(self, ts, action):
        after = super().step(ts, action)
        return after._replace(aux={**after.aux, "trial": ts.aux["trial"]})


class LongTriesEnv(SpreadStartEnv):
    """In half of the training games, chosen at their start, half of the stretches of HOLD decisions replace the learner's command by one
    random command, uniform over the whole range. The learner gets no slope from a replaced command. The rest is SpreadStartEnv."""
    HOLD = 40  # 1.3 s. From reference/random_tries.py, where shorter pushes won less often or never

    def batch_reset(self, key, n):
        state = super().batch_reset(key, n)
        k1, k2 = jax.random.split(jax.random.fold_in(key, 2))
        trial = jnp.where(jax.random.bernoulli(k1, .5, (n,)), jax.random.randint(k2, (n,), 1, 2**30), 0)  # 0: a normal game
        return state._replace(ts=state.ts._replace(aux={**state.ts.aux, "trial": trial}))

    def tried(self, state):
        """(replaced or not, the random command) of each game at this moment"""
        def one(trial, stretch):
            k1, k2 = jax.random.split(jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(0), trial), stretch))
            return (trial > 0) & jax.random.bernoulli(k1), jax.random.uniform(k2, (self.nu,), minval=-1., maxval=1.)
        trial = state.ts.aux["trial"]
        return jax.vmap(one)(trial, state.ts.t // self.hold(trial))

    def hold(self, trial):
        return self.HOLD

    def batch_step(self, state, action):
        use, command = self.tried(state)
        return super().batch_step(state, jnp.where(use[:, None], command.astype(action.dtype), action))


class LongTriesTask(SpreadStartTask):
    """EXPERIMENTAL. One change from SpreadStartTask: the learner sometimes tries one random push for a while. It gets no hint about the
    level. Level, physics, reward and learner are untouched, and scores never use it."""
    name = TRIES_FAMILY
    training_env = LongTriesEnv

    def make_env(self, lib=None, eval_mode=False):
        if eval_mode:
            return super().make_env(lib, eval_mode)
        env = self.training_env(TrialPlant(engine=self.physics), self.cfg)
        env.task.decisions = self.physics.level.params["max_timesteps"]
        return env


class MixedTriesEnv(LongTriesEnv):
    """The same, but each game draws the length of its pushes."""
    HOLDS = (10, 20, 40, 80)

    def hold(self, trial):
        return jnp.asarray(self.HOLDS)[trial % len(self.HOLDS)]


class MixedTriesTask(LongTriesTask):
    """EXPERIMENTAL. One change from LongTriesTask: pushes last 10, 20, 40 or 80 decisions, a new draw for each game."""
    name = MIXED_FAMILY
    training_env = MixedTriesEnv


def raw_mean(mean, reference):
    """Normalizer mean for original observations: (x - reference) - mean = x - (reference + mean)."""
    return mean + reference


def overrides(task, *, free_disk=False):
    require(task in SCENES and (not free_disk or task == SCENES[0]), "unknown transfer task")
    return [f"task.family={DISK_FAMILY if free_disk else FAMILY}", f'task.env="{task}"']


def resolved_transfer(task, root=ROOT, *, free_disk=False):
    base, protocol = recipe("cheetah-run", root)
    cls = FreeDiskTask if free_disk else EngineTask
    if cls.name not in registry.names():
        registry.register(cls.name, cls)
    require(registry.get(cls.name) is cls, "task registration collision")
    for experiment in (CenteredTask, DemoStartTask, ThrusterSlopeTask, SpreadStartTask, LongTriesTask, MixedTriesTask):
        if experiment.name not in registry.names():
            registry.register(experiment.name, experiment)
    result = resolve(Path(root)/CONFIG, overrides(task, free_disk=free_disk))
    require(base.values.keys() == result.values.keys() and
            {k for k in base.values if base.values[k] != result.values[k]} == {"task.family", "task.env"}
            and result.config.learner == base.config.learner, "unexpected learner or runtime override")
    return result, protocol
