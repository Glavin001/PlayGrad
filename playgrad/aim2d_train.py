"""One-click Player-1 gallery training with NablaPO, evaluated on the native score."""
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
from nablapo.cli.train import main
from nablapo.config.schema import opt
from nablapo.tasks import registry
from nablapo.tasks.api import Built, ObsLayout, SamplerSpace, Segment

from playgrad import aim2d
from playgrad.evaluate import policy
from playgrad.files import read, write
from playgrad.nabla import Control, PlayGradTask, State


@dataclass(frozen=True)
class Config:
    family: str = opt("gallery", "PlayGrad gallery", choices=("playgrad", "gallery"))
    env: str = opt("aim2d", "Player-1 2D aim", choices=("aim", "aim2d"), bitwise=True)


def features(scene):
    """Only geometric target displacement in viewport fractions, before firing."""
    return (jnp.asarray(scene["target"], jnp.float32) - jnp.asarray(scene["cursor"], jnp.float32)
            ) / jnp.asarray(aim2d.SIZE, jnp.float32)


class Gallery(Control):
    def __init__(self):
        super().__init__("aim")
        seg = (Segment("screen_offset", 2),)
        self.obs = ObsLayout(seg, 1, (), critic=seg, actor_norm="running")

    def reset(self, key, start):
        k, kc = jax.random.split(key)
        scene = aim2d.initial(jax.random.bits(k), 1.)
        # Randomize cursor starts during training so a second shot can cross the viewport.
        scene["cursor"] = jax.random.uniform(kc, (2,))*jnp.asarray(aim2d.SIZE)
        return State(start, jnp.int32(0), self.action_origin, key, scene, features(scene))

    def step(self, s, action):
        scene = aim2d.advance(s.scene, 1000*jnp.clip(action, -1., 1.), jnp.int32(1))
        # Do not differentiate a hit or redirect the gradient towards a respawn.
        residual = features(dict(scene, target=s.scene["target"]))
        return State(s.index, s.ep+1, action, s.key, scene, residual)


class GalleryTask(PlayGradTask):
    name = "gallery"
    Config = Config

    def build(self, ctx):
        record = dict(physics={"backend": "jax_" + jax.default_backend()}, env="aim2d",
                      control="relative pointer with single click", reset="uniform cursor")
        return Built(Gallery(), SamplerSpace("env", 0), record, tuple(ctx["batch_sizes"]))


@lru_cache(maxsize=1)
def _viewer_actor():
    run = Path("reports/pilot/aim2d")
    return jax.jit(policy(run, read(run/"config.json")["values"]["run.updates"]))


def action(state):
    delta = _viewer_actor()(features(state)[None, :])[0]
    return [*jnp.rint(1000*delta).astype(jnp.int32).tolist(), 1]


def evaluate(run):
    seeds = jnp.arange(10000, 11024, dtype=jnp.uint32)
    with jax.enable_x64():
        initial = jax.jit(jax.vmap(aim2d.initial, (0, None)))(seeds, 1.)
    fire = jax.jit(jax.vmap(aim2d.advance, (0, 0, None)))
    scores = dict(first_seed=10000, difficulty=1, backend="jax_cpu", observations="screen offset")
    updates = read(run/"config.json")["values"]["run.updates"]
    for label, update in (("initial", 0), ("trained", updates)):
        predict = policy(run, update)
        delta = jnp.rint(1000*predict(features(initial))).astype(jnp.int32)
        write(run / f"{label}-actions.json",
              {str(seed): [x/1000, y/1000] for seed, (x, y) in zip(seeds.tolist(), delta.tolist())})
        with jax.enable_x64():
            after = fire(initial, delta, jnp.int32(1))
        next_delta = jnp.rint(1000*predict(features(after))).astype(jnp.int32)
        with jax.enable_x64():
            second = fire(after, next_delta, jnp.int32(1))
            scores[label] = dict(trials=len(seeds), hit_rate=float(after["hits"].mean()),
                                 mean_score=float(after["score"].mean()),
                                 second_hit_rate=float((second["hits"]-after["hits"]).mean()),
                                 mean_two_shot_score=float(second["score"].mean()))
    write(run / "evaluation.json", scores)
    print(scores)


if __name__ == "__main__":
    seed, out = sys.argv[1:]
    registry.register("gallery", GalleryTask)
    main(["configs/small.toml", "--out", out, "--set", f"run.seed={int(seed)}",
          "task.family=gallery", "task.env=aim2d", "learner.window.act_noise=0.04"])
    evaluate(Path(out))
