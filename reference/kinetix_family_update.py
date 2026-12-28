"""Original-cadence PPO updates and restartable readouts for a single L scene."""

import argparse
import json
import resource
import time
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import FunctionType

import jax
import numpy as np
from flax.serialization import to_bytes

from playgrad.files import sha, write
from reference.kinetix_family_ppo import gaussian_metrics, make_config
from scripts.kinetix_family_ppo import LEVELS, PROFILES, overrides


def schema(state):
    keyed, tree = jax.tree_util.tree_flatten_with_path(state)
    return [jax.tree_util.keystr(key) for key, _ in keyed], tree


def restore(template, root, index):
    names, tree = schema(template)
    if names != json.loads((root / "state_schema.json").read_text()):
        raise ValueError("Unexpected runner schema")
    with np.load(root / f"state-{index}.npz", allow_pickle=False) as archive:
        if len(archive.files) != len(names):
            raise ValueError("Runner leaf count changed")
        leaves = [archive[f"arr_{i}"] for i in range(len(names))]
    for a, b in zip(jax.tree.leaves(template), leaves, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Runner leaf shape or dtype changed")
    return jax.tree.unflatten(tree, leaves)


@jax.jit
def sample(state):
    obs = jax.tree.map(lambda x: x[None, :], state.last_obs)
    _, pi, value = state.train_state.apply_fn(
        state.train_state.params, state.hstate, (obs, state.last_done[None, :])
    )
    raw = pi.sample(seed=jax.random.split(state.rng.squeeze(0))[1])
    return raw[0], pi.log_prob(raw)[0], value[0]


def snapshot(state, cfg, out, index):
    if int(state.update_step) != index or int(state.train_state.step) != (
        index * cfg["num_minibatches"] * cfg["update_epochs"]
    ):
        raise ValueError("Wrong optimizer or rollout cadence")
    model = out / f"model-{index}.msgpack"
    leaves = [np.asarray(x) for x in jax.tree.leaves(state)]
    if any(x.dtype.hasobject or not np.isfinite(x).all() for x in leaves):
        raise ValueError("Runner leaves must be finite numeric arrays")
    if index == 0:
        write(out / "state_schema.json", schema(state)[0])
    path = out / f"state-{index}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, *leaves)
    restored = restore(state, out, index)
    for a, b in zip(leaves, jax.tree.leaves(restored), strict=True):
        if a.tobytes() != b.tobytes():
            raise ValueError("Runner state failed bitwise roundtrip")
    with model.open("xb") as f:
        f.write(to_bytes(state.train_state.params))
    actions, logp, values = map(np.asarray, sample(state))
    if not all(np.isfinite(x).all() for x in (actions, logp, values)):
        raise ValueError("Non-finite actor sample")
    if actions.shape != (cfg["num_train_envs"], 6):
        raise ValueError("Wrong training action width")
    return {
        "update": index,
        "optimizer_steps": int(state.train_state.step),
        "decisions": index * cfg["num_train_envs"] * cfg["num_steps"],
        "params_sha256": sha(model),
        "state_sha256": sha(path),
        "runner_leaves": len(leaves),
        "bitwise_roundtrip": True,
        "rng": np.asarray(state.rng).tolist(),
        "next_action_sample": {
            "shape": list(actions.shape),
            "sha256": sha256(actions.tobytes()).hexdigest(),
            "first_action": actions[0].tolist(),
            "first_log_prob": float(logp[0]),
            "first_value": float(values[0]),
        },
    }


def advance(keys, cfg):
    # Two splits per simulated step, one per epoch and the monitoring split.
    count = 2 * cfg["num_steps"] + cfg["update_epochs"] + int(cfg["use_wandb"])
    return jax.vmap(lambda k: jax.lax.fori_loop(
        0, count, lambda _, key: jax.random.split(key)[0], k
    ))(keys)


def run(update, state, cfg, out, *, source="original", stop=1, deadline=None):
    """Stop on an outer update boundary without replacing the trainer schedule."""
    from experiments import ppo

    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if source not in ("original", "nablaengine", "cpu_mujoco_fixture") or jax.device_count() != 1:
        raise ValueError("Expected a single-device native, fixture or original run")
    if source == "cpu_mujoco_fixture" and jax.default_backend() != "cpu":
        raise ValueError("Expected a CPU-only fixture")
    if any((out / name).exists() for name in ("state_schema.json", "update.json")):
        raise FileExistsError(out)
    if not 1 <= stop <= cfg["num_updates"]:
        raise ValueError("Invalid readout boundary")
    level = cfg["train_levels_list"][0].removesuffix(".json")
    profile = "matched" if cfg["action_type_str"] == "continuous" else "upstream"
    if cfg["rms_norm"] or not cfg["use_wandb"] or len(cfg["train_levels_list"]) != 1:
        raise ValueError("Unexpected upstream settings")
    info = {
        "level": level,
        "profile": profile,
        "source": source,
        "trainer_sha256": sha(ppo.__file__),
        "jax": jax.__version__,
        "platform": jax.default_backend(),
        "argv": overrides(level, profile),
        "num_train_envs": cfg["num_train_envs"],
        "num_steps": cfg["num_steps"],
        "schedule_updates": cfg["num_updates"],
        "monitoring": "independent evaluation, original RNG split retained",
        "checkpoints": [snapshot(state, cfg, out, 0)],
        "schema_sha256": sha(out / "state_schema.json"),
    }
    if stop > 1:
        info.update(stop_update=stop, readout_interval=cfg["eval_freq"],
                    checkpoint_interval=cfg["checkpoint_save_freq"], history=[])
    write(out / "initial.json", info)
    print("Saved initial state", flush=True)
    before = time.monotonic()
    compiled = update.lower(state, None).compile()
    info["compile_seconds"] = time.monotonic() - before
    mem = compiled.memory_analysis()
    if mem is not None:
        info["compiled_bytes"] = {
            key: int(getattr(mem, key)) for key in (
                "argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes"
            )
        }
    write(out / "compile.json", info)
    print("Compiled", info.get("compiled_bytes"), flush=True)
    check_key = jax.jit(lambda keys: advance(keys, cfg))
    elapsed = 0.
    start = time.monotonic()
    for index in range(1, stop + 1):
        before = time.monotonic()
        trained, metric = jax.block_until_ready(compiled(state, None))
        seconds = time.monotonic() - before
        elapsed += seconds
        np.testing.assert_array_equal(trained.rng, check_key(state.rng))
        state = trained
        # Empty completed-episode sets yield NaN in upstream PPO.
        means = {k: float(x) if np.isfinite(x) else None for k, x in metric.items()}
        info.update(rng_verified=True, completed_episode_means=means)
        if stop > 1:
            info["history"].append(dict(
                update=index, step_seconds=seconds, update_seconds_total=elapsed,
                elapsed_seconds=time.monotonic()-start, completed_episode_means=means,
            ))
        if index in (1, stop) or index % cfg["eval_freq"] == 0 or index % cfg["checkpoint_save_freq"] == 0:
            if stop > 1:
                print("Saving", index, "after", elapsed, "update seconds", flush=True)
            point = snapshot(state, cfg, out, index)
            if index == 1 and info["checkpoints"][0]["params_sha256"] == point["params_sha256"]:
                raise ValueError("No policy change")
            info["checkpoints"].append(point)
            if stop > 1:
                # Preserve complete readouts on a supervised timeout.
                temp = out / "progress.tmp"
                write(temp, info)
                temp.replace(out / "progress.json")
                if deadline is not None and index < stop:
                    # Stop only at an upstream readout, independent of performance.
                    # Reserve one measured snapshot duration for the final write.
                    now = time.monotonic()
                    remaining = min(stop, (index // cfg["eval_freq"] + 1) * cfg["eval_freq"]) - index
                    if now + remaining * elapsed / index + (now - before) >= deadline:
                        break
    if deadline is not None:
        info.update(completed_updates=index, budget_exhausted=index < stop)
    info["step_seconds"] = elapsed / index
    info["decisions_per_second"] = cfg["num_train_envs"] * cfg["num_steps"] / info["step_seconds"]
    info["projected_training_days"] = cfg["num_updates"] * info["step_seconds"] / 86400
    info["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(out / "update.json", info)
    print("Saved update", info["step_seconds"], "seconds", flush=True)
    return info


def initialize(level, profile):
    """Suppress unused evaluation setup and callbacks. Preserve the trainer RNG."""
    from experiments import ppo

    cfg, params, static = make_config(level, profile)
    key = jax.random.split(jax.random.PRNGKey(cfg["seed"]))[1]
    code = ppo.make_train
    # The separate evaluator scores immutable models on the same authored level.
    scope = dict(code.__globals__, get_randomly_sampled_eval_levels=lambda *_: None)
    trainer = FunctionType(code.__code__, scope, code.__name__, code.__defaults__)
    train = trainer(dict(cfg, use_wandb=False), params, static, return_update_step_and_init_state=True)
    step, initial = train(key)

    @jax.jit
    def update(state, unused=None):
        with gaussian_metrics() if profile == "matched" else nullcontext():
            nxt, metric = step(state, unused)
        keys = jax.vmap(lambda k: jax.random.split(k)[0])(nxt.rng)
        return nxt._replace(rng=keys), metric

    return update, initial, cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("level", choices=LEVELS)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(*initialize(args.level, args.profile), args.out)
