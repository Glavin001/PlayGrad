"""No-op counterfactuals for the frozen procedural evaluation, in original Kinetix."""
import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.environment.wrappers import LogWrapper
from kinetix.util import generate_params_from_config, make_eval_fn, normalise_config
from kinetix.util.eval_utils import EvalSpec

from playgrad.files import read, sha, write
from reference.transfer_random import Deterministic, fingerprint, restore, policy_call
from scripts.official_kinetix import ROOTS, compose_recipe
from scripts.official_kinetix_random import ATTEMPTS, LEVELS, POLICY_KEY, plan, rates
from scripts.official_nabla import package_check
from scripts.transfer_panel import ROOT, check_lock, require


def run(size, out):
    package_check("cheetah-run")
    lock = check_lock()
    published = read(ROOT/"procedural"/size/"panel.json")
    start = time.monotonic()
    sample, _, sampler = plan("sfl-paper", size)
    require(sampler == published["sampler"], "Sampler changed")
    levels = jax.block_until_ready(sample())
    require(fingerprint(levels) == published["sample"], "Different initial levels")
    raw, _, _ = compose_recipe(ROOTS["release"], "ppo", ["env_size="+size, "eval=eval_all"])
    params, fixed = generate_params_from_config(normalise_config(raw, "PPO", save_config=False))
    native = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed)
    noop = native.action_type.noop_action()
    evaluate = make_eval_fn(LogWrapper(native), params, ATTEMPTS)
    runs = read(ROOT/"summary.json")["runs"]
    scores = {}
    for job, record in lock["runs"].items():
        if not record["level"].startswith(size+"/"):
            continue
        spec, weights = restore(Path("reports/modal")/job/"bench", record["checkpoints"]["final"])
        archived = read(ROOT/"procedural"/size/job/"final.json")
        require(archived["weights"] == fingerprint(weights), "Changed final policy")
        if not scores:
            predict, _ = policy_call(spec)
            expected = spec["network"], spec["control"]

            def apply(pair, carry, inputs):
                parameters, selection = pair
                commands = predict(parameters, inputs[0])
                return carry, Deterministic(jnp.where(selection, commands, noop)), None

            @jax.jit
            def score(weights, selected, states):
                state = TrainState(step=0, apply_fn=apply, params=(weights, selected), tx=None, opt_state=None)
                panel = EvalSpec(states, LEVELS, [f"sampled/{i:03d}" for i in range(LEVELS)], False)
                return evaluate(jax.random.PRNGKey(POLICY_KEY), state, {"sampled":panel})["sampled"].episode_metrics

        require(expected == (spec["network"], spec["control"]), "Layout changed")
        used = np.zeros(noop.shape, dtype=bool)
        used[runs[job]["active"]] = True
        choices = {job+"/source":used, job+"/other":~used}
        if not scores:
            choices = {"unmasked":np.ones_like(used), "noop":np.zeros_like(used), **choices}
        for name, mask in choices.items():
            metric = rates(jax.device_get(score(weights, mask, levels)))
            require(all(k in (0,ATTEMPTS) for k in metric["wins_by_level"]), "Unexpected stochastic result")
            if name == "unmasked":
                require(metric == archived["metrics"], "Unmasked replay changed")
            scores[name] = dict(metrics=metric, channels=np.flatnonzero(mask).tolist(),
                                actor=archived["actor"], job=job)
            print(size, name, metric["wins"], flush=True)
    write(out/(size+".json"), dict(scores=scores, size=size, sample=published["sample"],
                                    elapsed_seconds=time.monotonic()-start, source=sha(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=["s","m"])
    p.add_argument("--out", type=Path, default=ROOT/"controls")
    args = p.parse_args()
    run(args.size, args.out)
