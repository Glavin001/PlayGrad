"""Frozen PPO actor diagnostics in pinned CPU Jax2D, always in a separate process."""

import argparse
import time
from pathlib import Path

import jax
import numpy as np
import optax
from flax.serialization import msgpack_restore
from flax.training.train_state import TrainState
from kinetix.models import make_network_from_config
from kinetix.util import make_eval_fn
from kinetix.util.eval_utils import EvalSpec
from kinetix.util.train_utils import make_env

from playgrad.files import read, sha, write
from reference.kinetix_family_ppo import make_config
from reference.original import load_evaluation_levels
from scripts.kinetix_family_ppo import SOURCE, overrides


def score(root):
    receipt = read(root / "update.json")
    level, profile = receipt["level"], receipt["profile"]
    if receipt["trainer_sha256"] != sha(SOURCE / "experiments/ppo.py"):
        raise ValueError("Unexpected upstream trainer")
    if receipt["argv"] != overrides(level, profile) or not receipt["rng_verified"]:
        raise ValueError("Unexpected trainer inputs")
    cfg, params, static = make_config(level, profile)
    scenes, _ = load_evaluation_levels(cfg["eval_levels"], static_env_params_override=static)
    env = make_env(cfg, static, params)
    net = make_network_from_config(env, params, cfg)
    attempts = cfg["eval_num_attempts"]
    spec = EvalSpec(scenes, 1, cfg["eval_levels"], plot_videos=False)
    evaluate = make_eval_fn(env, params, attempts)

    # Match upstream examples/example_pretrained.py. The same seed pairs
    # checkpoints, and each policy receives its own real observations.
    @jax.jit
    def replay(state):
        return evaluate(jax.random.PRNGKey(1), state, {"hand_designed": spec})[
            "hand_designed"
        ].episode_metrics

    rows = []
    stop = receipt.get("completed_updates", receipt.get("stop_update", 1))
    expected = sorted({0, 1, stop, *range(0, stop, cfg["eval_freq"]),
                       *range(0, stop, cfg["checkpoint_save_freq"])})
    if not 1 <= stop <= cfg["num_updates"] or receipt["schedule_updates"] != cfg["num_updates"]:
        raise ValueError("PPO schedule drift")
    for index, item in zip(expected, receipt["checkpoints"], strict=True):
        path = root / f"model-{index}.msgpack"
        if (index != item["update"] or item["params_sha256"] != sha(path)
                or item["decisions"] != index * cfg["num_train_envs"] * cfg["num_steps"]):
            raise ValueError("Mismatched policy")
        model = msgpack_restore(path.read_bytes())
        state = TrainState.create(apply_fn=net.apply, params=model, tx=optax.identity())
        start = time.monotonic()
        result = jax.block_until_ready(replay(state))
        metrics = {
            k: float(np.asarray(getattr(result, k))[0])
            for k in ("episode_solve_rates", "episode_lengths", "episode_returns")
        }
        if not all(np.isfinite(v) for v in metrics.values()):
            raise ValueError("Non-finite frozen evaluation")
        rows.append(dict(
            **metrics,
            update=index, sha256=sha(path), decisions=item["decisions"],
            wins=round(attempts * metrics["episode_solve_rates"]),
            elapsed_seconds=time.monotonic() - start,
        ))
    return {
        "level": level, "profile": profile, "source": receipt["source"],
        "update_sha256": sha(root / "update.json"),
        "original_runtime": "Kinetix Jax2D",
        "evaluation": "frozen closed loop, first episodes on the training level",
        "evaluation_seed": 1, "attempts": attempts, "steps": params.max_timesteps,
        "dense_reward_scale": params.dense_reward_scale, "checkpoints": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = score(args.root)
    print(result)
    write(args.out or args.root / "original.json", result)
