"""Run pinned NablaPO with its own logging fallback for a missing, unused bound.

Trainer.run calculates g_max before checking whether the critic or sampler
consumes it. The released engine sets Brax max_reward to None. This shim
only affects the training BenchEnv metadata, never the engine or reward.
"""
import sys
from unittest.mock import patch

from scripts.official_nabla import BRAX_ASSETS, package_check, require


def adapt(built, value_bound):
    require(not value_bound and built.space.kind == "env", "reward bound in use")
    require(built.env.max_reward is None, "unexpected engine reward metadata")
    # trainer.py:723 uses this exact normalization for logging in this case.
    built.env.max_reward = built.env.max_reward or 1.0
    return built


def main(args):
    from nablapo.cli.train import main as train
    from nablapo.core.trainer import Trainer
    from nablapo.tasks.bench.task import BenchTask

    original = Trainer.run

    def run(self):
        cfg = self.cfg
        require(cfg.task.env in BRAX_ASSETS and type(self.task) is BenchTask, "expected stock Brax")
        package_check(cfg.task.env)
        build = self.task.build
        def compatible(ctx):
            return adapt(build(ctx), cfg.learner.critic.value_bound)
        with patch.object(self.task, "build", compatible):
            return original(self)

    with patch.object(Trainer, "run", run):
        return train(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
