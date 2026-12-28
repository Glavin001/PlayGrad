"""Evaluate fresh checkpoint loads against hard events, apart from training reward."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core import checkpoint
from nablapo.nets import actor

from playgrad import aim
from playgrad.files import read, write
from playgrad.physics import Thrust


def policy(run, update):
    spec = actor.ActorSpec(**read(run / "policy_spec.json")["network"])
    arrays, meta = checkpoint.read(run / f"ckpt/actor_{update:06d}.npz")
    if meta["update"] != update or not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("invalid checkpoint")
    params = checkpoint.restore(arrays, "actor", actor.init(jax.random.PRNGKey(0), spec))
    apply = actor.make(spec)[0]
    return lambda obs: jnp.clip(apply(params, obs, jnp.empty((*obs.shape[:-1], 0))), -1, 1)


def evaluate(run):
    config = read(run / "config.json")["values"]
    env = config["task.env"]
    scores = {}
    for label, update in [("initial", 0), ("trained", config["run.updates"])]:
        predict = policy(run, update)
        if env == "aim":
            seeds = jnp.arange(10000, 11024, dtype=jnp.uint32)
            s = jax.jit(jax.vmap(aim.reset))(seeds)
            obs = jax.vmap(aim.error)(s.target, s.view)
            action = jnp.round(1000*predict(obs))/1000
            after = jax.vmap(aim.step)(s, action)
            scores[label] = dict(hit_rate=float(after.hits.mean()), trials=len(seeds),
                                 angular_rmse=float(jnp.sqrt(jnp.mean(jax.vmap(aim.error)(s.target, after.view)**2))))
            write(run / f"{label}-actions.json", dict(zip(map(str, seeds.tolist()), action.tolist())))
        else:
            sim = Thrust()
            q = sim.reset()["q"]
            gaps = [q[0]-q[6], *np.linspace(.55, 1.55, 32)]
            strengths = ((predict(jnp.asarray(gaps)[:, None])[:, 0]+1)*.5).tolist()
            rows = []
            for i, (gap, strength) in enumerate(zip(gaps, strengths)):
                last = list(sim.episode(strength, gap if i else None))[-1]
                rows.append(dict(gap=gap, strength=strength, steps=last["step"],
                                 event=last["event"], score=last["score"]))
            write(run / f"{label}-actions.json", rows)
            scores[label] = dict(h4=rows[0], variants=32,
                                 variant_success=sum(r["event"] == 1 for r in rows[1:])/32)
    write(run / "evaluation.json", scores)
    print(scores)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
