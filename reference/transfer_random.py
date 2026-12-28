"""Frozen continuous actors in the release Kinetix procedural evaluator."""
import argparse
from hashlib import sha256
from pathlib import Path
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.environment.wrappers import LogWrapper
from kinetix.util import generate_params_from_config, make_eval_fn, normalise_config
from kinetix.util.eval_utils import EvalSpec
from nablapo.core import checkpoint
from nablapo.nets import actor

from playgrad.files import read, sha, write
from scripts.official_kinetix import ROOTS, compose_recipe
from scripts.official_kinetix_random import ATTEMPTS, LEVELS, POLICY_KEY, plan, rates
from scripts.official_nabla import package_check
from scripts.transfer_panel import ACTORS, ROOT, check_lock, require


class Deterministic(NamedTuple):
    value: jax.Array

    def sample(self, seed):
        return self.value


def restore(path, label):
    spec = read(path/"policy_spec.json")
    net = actor.ActorSpec(**spec["network"])
    c = spec["control"]
    lo, hi = map(np.asarray, c["control_range"])
    require(c["action_mode"] == "normalized" and c["output"] == "clip" and net.goal_dim == 0
            and np.all(lo == -1) and np.all(hi == 1), "Unsupported command normalization")
    file = path/f"ckpt/actor_{label['update']:06d}.npz"
    require(sha(file) == label["sha256"], "Wrong checkpoint")
    arrays, meta = checkpoint.read(file)
    require(meta["actor"] == "ema" and meta["update"] == label["update"], "Wrong EMA update")
    seed = read(path/"config.json")["values"]["run.seed"]
    template = actor.init(jax.random.PRNGKey(seed), net)
    params = checkpoint.restore(arrays, "actor", template)
    return spec, params


def policy_call(spec):
    predict = actor.make(actor.ActorSpec(**spec["network"]))[0]

    def commands(weights, obs):
        raw = predict(weights, obs, obs[..., :0])
        return -1. + (jnp.clip(raw, -1., 1.) + 1.) * .5 * 2.

    def apply(weights, carry, inputs):
        obs, _ = inputs
        return carry, Deterministic(commands(weights, obs)), None

    return commands, apply


def fingerprint(tree):
    h = sha256()
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        a = np.asarray(leaf)
        h.update(repr((jax.tree_util.keystr(path), a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def run(size, out, preflight=False):
    package_check("cheetah-run")
    lock = check_lock()
    start = time.monotonic()
    # The sampler is exactly the one from the released-weight panel, including
    # its native no-op filtering. The SFL inference function is never invoked.
    sample, _, sampler = plan("sfl-paper", size)
    raw, _, _ = compose_recipe(ROOTS["release"], "ppo", ["env_size="+size, "eval=eval_all"])
    cfg = normalise_config(raw, "PPO", save_config=False)
    params, fixed = generate_params_from_config(cfg)
    native = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed)
    env = LogWrapper(native)
    evaluate = make_eval_fn(env, params, ATTEMPTS)
    levels = jax.eval_shape(sample) if preflight else jax.block_until_ready(sample())
    sample_time = time.monotonic() - start
    width = jax.eval_shape(jax.vmap(native.get_obs), levels).shape[-1]
    sample_sha = None if preflight else fingerprint(levels)
    selected = {k:v for k,v in lock["runs"].items() if v["level"].startswith(size+"/")}
    results, cache = {}, {}
    for job, record in selected.items():
        require(record["observation"] == width and record["action"] == native.action_type.noop_action().size,
                "Unsupported native observation layout")
        path = Path("reports/modal")/job/"bench"
        for stage in ACTORS:
            label = record["checkpoints"][stage]
            spec, weights = restore(path, label)
            if not results:
                expected = spec["network"], spec["control"]
                commands, apply = policy_call(spec)

                @jax.jit
                def score(weights, levels):
                    state = TrainState(step=0, apply_fn=apply, params=weights, tx=None, opt_state=None)
                    panel = EvalSpec(levels_to_eval_on=levels, number_of_levels=LEVELS,
                                     level_names=[f"sampled/{i:03d}" for i in range(LEVELS)], plot_videos=False)
                    return evaluate(jax.random.PRNGKey(POLICY_KEY), state, {"sampled":panel})["sampled"].episode_metrics

            require(expected == (spec["network"], spec["control"]), "Changed network")
            tape = ROOT/"episodes"/job/record["level"]/stage/"native.npz"
            with np.load(tape) as original:
                predicted = np.asarray(commands(weights, jnp.asarray(original["observations"])))
                delta = float(np.max(abs(predicted-original["actions"])))
                require(np.isfinite(delta), "Nonfinite command")
            key = fingerprint(weights)
            name = job+"/"+stage
            if preflight:
                shape = jax.eval_shape(score, weights, levels)
                require(shape.episode_solve_rates.shape == (LEVELS,), "Invalid metric shape")
                print(name, width, delta, key[:10], flush=True)
                results[name] = None
                continue
            begin = time.monotonic()
            reuse = cache.get(key)
            if reuse:
                metric = results[reuse]["metrics"]
            else:
                metric = rates(jax.device_get(score(weights, levels)))
                cache[key] = name
            require(all(w in (0, ATTEMPTS) for w in metric["wins_by_level"]), "Non-deterministic outcome")
            row = dict(metrics=metric, reused_from=reuse, wall_seconds=time.monotonic()-begin,
                       actor=label["sha256"], weights=key, original_command_max_error=delta, tape=sha(tape),
                       update=label["update"], panel=sample_sha, source=sha(__file__))
            results[name] = row
            write(out/size/(name+".json"), row)
            print(size, name, metric["wins"], row["wall_seconds"], flush=True)
    if not preflight:
        write(out/size/"panel.json", dict(sample=sample_sha, sampler=sampler, sample_seconds=sample_time,
              elapsed_seconds=time.monotonic()-start, size=size, results=list(results), width=width,
              source=sha(__file__), protocol=sha(ROOT/"protocol.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=["s","m"])
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT/"procedural")
    args = p.parse_args()
    run(args.size, args.out, args.preflight)
