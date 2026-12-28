"""Preflight the release checkpoint protocol on its specified procedural panel.

The panel size, attempts and sampler come from the release README and cards.
Use the pretrained example's evaluation key. Neither card records the original
action-sampling key used to compute its random-panel summary.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts.kinetix_sfl_fetch import HASHES, REVISION, checkpoint
from scripts.official_kinetix import (
    BASE,
    PINS,
    ROOTS,
    check,
    compare,
    compose_recipe,
    normalized,
)

LEVELS = 512
ATTEMPTS = 5
POLICY_KEY = 1
SIZES = ("s", "m", "l")


def rates(metric):
    """Preserve all first-episode outcomes as integer wins, including zeroes."""
    count = np.asarray(metric.episode_solve_rates) * ATTEMPTS
    if (
        count.shape != (LEVELS,)
        or not np.isfinite(count).all()
        or (count < 0).any()
        or (count > ATTEMPTS).any()
    ):
        raise ValueError("Invalid Kinetix solve array")
    wins = np.rint(count).astype(np.int32)
    np.testing.assert_allclose(count, wins, rtol=0, atol=1e-5)
    solved = float(metric.episode_solve_rates_best_of_k)
    np.testing.assert_allclose(solved, np.mean(wins > 0), rtol=0, atol=1e-6)
    lengths = np.asarray(metric.episode_lengths)
    returns = np.asarray(metric.episode_returns)
    if (
        returns.shape != count.shape
        or lengths.shape != count.shape
        or not np.isfinite(returns).all()
        or not np.isfinite(lengths).all()
        or lengths.min() < 1
        or lengths.max() > 256
    ):
        raise ValueError("Invalid Kinetix trajectory metrics")
    return {
        "wins": int(wins.sum()),
        "fraction_solved_at_least_once": solved,
        "solve_rate": float(wins.sum() / (LEVELS * ATTEMPTS)),
        "wins_by_level": wins.tolist(),
        "episode_lengths": lengths.tolist(),
        "episode_returns": returns.tolist(),
    }


def plan(agent, size):
    import jax
    import optax
    from flax.training.train_state import TrainState
    from kinetix.models import make_network_from_config
    from kinetix.util import (
        generate_params_from_config,
        load_pretrained_checkpoint,
        make_eval_fn,
        normalise_config,
    )
    from kinetix.util.eval_utils import EvalSpec
    from kinetix.util.train_utils import get_randomly_sampled_eval_levels, make_env

    params, card = load_pretrained_checkpoint(str(checkpoint(agent)))
    targets = card["evaluation"]["random"]
    compare("attempts", targets["attempts_per_level"], ATTEMPTS)
    compare("level count", targets["num_levels"], len(SIZES) * LEVELS)
    compare(
        "checkpoint metadata", targets, read(BASE / "evidence.json")["agents"][agent]["targets"]["random"]
    )
    raw, _, _ = compose_recipe(ROOTS["release"], "ppo", ["env_size=" + size, "eval=eval_all"])
    # Verify loaded release package, normalisation and size fields before overriding the network.
    effective = normalized("release", "ppo", raw)
    conf = normalise_config(raw, "PPO", save_config=False)
    conf.update(card["model"])
    env_params, fixed = generate_params_from_config(conf)
    conf["static_env_params"] = effective["static_env_params"]
    env = make_env(conf, fixed, env_params)
    network = make_network_from_config(env, env_params, conf)
    train = TrainState.create(apply_fn=network.apply, params=params, tx=optax.identity())

    # No sampling or policy changes between shape check and live mode.
    def sample():
        return get_randomly_sampled_eval_levels(conf, env_params, fixed, env, LEVELS)

    evaluation = make_eval_fn(env, env_params, ATTEMPTS)

    def score(levels):
        spec = EvalSpec(
            levels_to_eval_on=levels,
            number_of_levels=LEVELS,
            level_names=[f"sampled/{i:03d}" for i in range(LEVELS)],
            plot_videos=False,
        )
        return evaluation(jax.random.PRNGKey(POLICY_KEY), train, {"sampled": spec})[
            "sampled"
        ].episode_metrics

    info = {
        "agent": agent,
        "size": size,
        "level_count": LEVELS,
        "attempts_per_level": ATTEMPTS,
        "agent_parameters": sum(x.size for x in jax.tree.leaves(params)),
        "action_type": effective["action_type_str"],
        "observation_type": effective["observation_type_str"],
        "legacy_entity_id": card["model"]["legacy_entity_id"],
        "level_filter_n_steps": conf["level_filter_n_steps"],
        "level_filter_sample_ratio": conf["level_filter_sample_ratio"],
        "filter_levels": conf["filter_levels"],
        "level_key": 100,
        "evaluation_key": POLICY_KEY,
        "level_source": "kinetix/util/train_utils.py:59-70",
        "evaluation_key_source": "examples/example_pretrained.py:72",
        "card_evaluation_key": "undocumented",
        "card_target": targets[size],
        "checkpoint_revision": REVISION,
        "checkpoint_digests": HASHES[agent],
        "kinetix_revision": PINS["release"],
        "jax": jax.__version__,
        "script_sha256": sha(__file__),
    }
    return sample, score, info


def preflight():
    import jax

    records = []
    for size in SIZES:
        for agent in HASHES:
            sample, score, info = plan(agent, size)
            levels = jax.eval_shape(sample)
            metric = jax.eval_shape(score, levels)
            if any(
                r.shape != (() if k == "episode_solve_rates_best_of_k" else (LEVELS,))
                for k, r in metric._asdict().items()
            ):
                raise ValueError(f"Unexpected upstream result shapes {metric}")
            count = sum(math.prod(x.shape) * x.dtype.itemsize for x in jax.tree.leaves(levels))
            records.append(
                dict(
                    info,
                    output_shapes={k: list(v.shape) for k, v in metric._asdict().items()},
                    level_tensor_bytes=count,
                )
            )
            print(agent, size, count, "level bytes", flush=True)
        jax.clear_caches()
    return {"scope": "JAX abstract evaluation only", "simulator_steps_executed": 0, "profiles": records}


def replay(agent, size):
    import jax

    start = time.monotonic()
    sample, score, info = plan(agent, size)
    levels = jax.block_until_ready(sample())
    t = time.monotonic()
    metric = jax.device_get(score(levels))
    results = rates(metric)
    return dict(
        info,
        results=results,
        setup_and_sampling_s=t - start,
        evaluation_s=time.monotonic() - t,
        delta_from_card=results["solve_rate"] - info["card_target"],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="mode", required=True)
    subs.add_parser("preflight")
    p = subs.add_parser("score")
    p.add_argument("agent", choices=HASHES)
    p.add_argument("size", choices=SIZES)
    p.add_argument("destination", type=Path)
    args = cli.parse_args()
    check(BASE)
    if args.mode == "preflight":
        write(BASE / "random_preflight.json", preflight())
        return
    if args.destination.exists():
        raise FileExistsError(args.destination)
    write(args.destination, replay(args.agent, args.size))


if __name__ == "__main__":
    main()
