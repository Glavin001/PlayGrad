"""Measure candidate success with a small random policy, then refresh and replay."""
import numpy as np

from playgrad.files import write
from playgrad.levels import Level
from playgrad.procedural import Curriculum, sample


def evaluate(seeds):
    for seed, scene in zip(seeds, sample(seeds=seeds), strict=True):
        level = Level("sfl", scene=scene)
        rng = np.random.default_rng(seed)
        solves = 0
        for _ in range(4):
            state = level.reset()
            # One held control per episode. No training or privileged feedback.
            action = rng.uniform([-1.]*4+[0.]*2, 1.)
            while not (state["terminated"] or state["truncated"]):
                state = level.step(state, action)
            solves += int(state["event"] == 1)
        yield solves, 4


if __name__ == "__main__":
    sampler = Curriculum(17, candidates=8, keep=2)
    for _ in range(2):
        sampler.draw(4, evaluate)
    write("reports/procedural-sfl.json", dict(mode="random", size="s", seed=17,
                                             backend="mujoco_cpu", policy="held_uniform",
                                             log=sampler.log))
    print([r["solved_fraction"] for r in sampler.log[0]["candidates"]])
