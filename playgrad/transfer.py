"""Run the released NablaPO benchmark learner with full NablaEngine Kinetix dynamics."""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import jax
import nablaengine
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
INITIAL_SCENES = ("s/h4_thrust_aim", "s/h2_one_wheel_car", "m/arm_left", "l/h16_thruster_goal")
FAMILY_SCENES = ("l/h4_cartpole", "l/mjc_hopper", "l/mjc_walker", "l/mjc_half_cheetah",
                 "l/hard_cartpole_thrust", "l/hard_cartpole_wheels", "l/mjc_hopper_easy",
                 "l/mjc_walker_easy", "l/mjc_half_cheetah_easy")
# The levels where the paper's PPO does worst (docs/paper-ppo.json), without those that a loader bug plays at the wrong gravity
STRUGGLE_SCENES = ("l/h2_car_ramp", "l/h6_lorry", "l/lever_puzzle", "l/rail", "l/grasp_hard", "s/h9_explode_then_thrust_over",
                   "l/car_swing_around", "l/h15_swing_up", "l/car_launch")
SCENES = INITIAL_SCENES + FAMILY_SCENES + STRUGGLE_SCENES


@dataclass(frozen=True)
class TransferConfig(BenchConfig):
    family: str = opt(FAMILY, "Kinetix continuous controls with NablaEngine", choices=("bench", FAMILY, DISK_FAMILY, CENTERED_FAMILY))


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
    if CenteredTask.name not in registry.names():
        registry.register(CenteredTask.name, CenteredTask)
    result = resolve(Path(root)/CONFIG, overrides(task, free_disk=free_disk))
    require(base.values.keys() == result.values.keys() and
            {k for k in base.values if base.values[k] != result.values[k]} == {"task.family", "task.env"}
            and result.config.learner == base.config.learner, "unexpected learner or runtime override")
    return result, protocol
