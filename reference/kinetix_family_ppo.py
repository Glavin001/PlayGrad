"""In-process adapter for the release Kinetix single-level PPO recipe."""

from contextlib import contextmanager
from unittest.mock import patch

from scripts.kinetix_family_ppo import SOURCE, overrides


def make_config(level, profile="matched"):
    from experiments import ppo
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    import reference.original  # noqa: F401  the authors' gravity, for training and scoring

    with initialize_config_dir(config_dir=str(SOURCE / "configs"), version_base=None):
        raw = compose(config_name="ppo", overrides=overrides(level, profile))
    cfg = ppo.normalise_config(OmegaConf.to_container(raw), "PPO", save_config=False)
    params, static = ppo.generate_params_from_config(cfg)
    cfg["env_params"] = ppo.to_state_dict(params)
    cfg["static_env_params"] = ppo.to_state_dict(static)
    return cfg, params, static


@contextmanager
def gaussian_metrics():
    """Supply PPO's auxiliary entropy-by-binding diagnostic for a diagonal normal."""
    import distrax

    def per_control(pi):
        return distrax.Normal(pi.mean(), pi.stddev()).entropy()

    # experiments/ppo.py computes entropy_disentangled solely in the aux
    # metrics. Do not override the distribution's entropy(), sample or log_prob.
    cls = distrax.MultivariateNormalDiag
    if hasattr(cls, "entropy_disentangled"):
        raise RuntimeError("Upstream distribution changed. Review the adapter.")
    with patch.object(cls, "entropy_disentangled", per_control, create=True):
        yield


def trace(level, profile):
    """Abstractly execute the entire pinned PPO entry, including the sampled evaluation branch."""
    import jax
    from experiments import ppo

    cfg, params, static = make_config(level, profile)
    key = jax.random.split(jax.random.PRNGKey(cfg["seed"]))[1]
    # The level loaders expand real JSON arrays and check concrete masses.
    # Materialize once before staging, as the entry point does outside jit.
    reset = ppo.make_reset_fn_from_config(cfg, params, static)
    evaluation = ppo.load_evaluation_levels(cfg["eval_levels"])
    envs = (
        ppo.make_env(cfg, static, params, reset),
        ppo.make_env(cfg, evaluation[1], params, None),
    )

    def staged(rng):
        train = ppo.make_train(dict(cfg), params, static)
        return train(rng)

    def abstract():
        with (
            patch.object(ppo, "make_reset_fn_from_config", return_value=reset),
            patch.object(ppo, "load_evaluation_levels", return_value=evaluation),
            patch.object(ppo, "make_env", side_effect=envs),
        ):
            return jax.eval_shape(staged, key)

    gap = None
    try:
        output = abstract()
    except AttributeError as exc:
        if profile != "matched" or "entropy_disentangled" not in str(exc):
            raise
        gap = str(exc)
        with gaussian_metrics():
            output = abstract()

    state = output["runner_state"]
    size = lambda x: sum(y.size * y.dtype.itemsize for y in jax.tree.leaves(x))
    return {
        "mode": "jax.eval_shape",
        "unadapted_error": gap,
        "gaussian_metric_adapter": gap is not None,
        "parameters": sum(y.size for y in jax.tree.leaves(state.train_state.params)),
        "runner_storage_bytes": size(state),
        "observation_batch_bytes": size(state.last_obs),
        "rollout_observations_bytes": size(state.last_obs) * cfg["num_steps"],
        "metric_shapes": jax.tree.map(lambda v: list(v.shape), output["metric"]),
    }


def first_decisions(levels, profile):
    """Time just the release's first batched actor / physics step, without updates."""
    from contextlib import nullcontext
    from hashlib import sha256
    from statistics import median
    from time import monotonic

    import jax
    import jax.numpy as jnp
    import numpy as np
    from experiments import ppo
    from flax.serialization import to_bytes

    cfg, params, static = make_config(levels[0], profile)
    n = cfg["num_train_envs"]
    if jax.device_count() != 1 or cfg["rms_norm"] or cfg["load_from_checkpoint"]:
        raise ValueError("First-step probe requires one device, no RMS and scratch parameters")
    reset = ppo.make_reset_fn_from_config(cfg, params, static)
    env = ppo.make_env(cfg, static, params, reset)
    # experiments/ppo.py: main, train, init and first rollout key splits.
    _, key = jax.random.split(jax.random.PRNGKey(cfg["seed"]))
    key, init_key = jax.random.split(key)
    train = jax.jit(lambda k: ppo.get_train_state_from_config(cfg, k, env, params))(init_key)
    key, reset_key = jax.random.split(key)
    reset_keys = jax.random.split(jax.random.split(reset_key, 1)[0], n)
    _, runner_key = jax.random.split(key)
    runner_key = jax.random.split(runner_key, 1)[0]
    h = ppo.GeneralActorCriticRNN.initialize_carry(n)

    @jax.jit
    def first(train, obs, state, h, rng):
        rng, action_key = jax.random.split(rng)
        _, dist, value = train.apply_fn(
            train.params, h,
            (jax.tree.map(lambda x: x[None, :], obs), jnp.zeros((1, n), bool)),
        )
        sample = dist.sample(seed=action_key)
        logp = dist.log_prob(sample)
        action = sample.squeeze(0)
        mask = ppo.get_valid_action_mask(state, static, action)
        _, step_key = jax.random.split(rng)
        # The trainer resets from a singleton list. Supplying its sole real
        # state explicitly gives all nine probes one common compiled executable.
        result = jax.vmap(env.step, in_axes=(0, 0, 0, None, 0))(
            jax.random.split(step_key, n), state, action, params, state.env_state,
        )
        return result, action, value, logp, mask, dist.entropy(), dist.entropy_disentangled()

    draw = jax.jit(jax.vmap(env.reset, in_axes=(0, None, None)), static_argnums=1)
    scenes, _ = ppo.load_evaluation_levels(list(levels), static_env_params_override=static)
    rows = {}
    with gaussian_metrics() if profile == "matched" else nullcontext():
        for index, level in enumerate(levels):
            scene = jax.tree.map(lambda x: x[index], scenes)
            obs, state = jax.block_until_ready(draw(reset_keys, params, scene))
            inputs = (train, obs, state, h, runner_key)
            if index == 0:
                executable = first.lower(*inputs).compile()
            start = monotonic()
            result, action, value, logp, mask, entropy, by_control = jax.block_until_ready(executable(*inputs))
            elapsed = monotonic() - start
            nxt, next_state, reward, done, info = result
            for x in jax.tree.leaves((nxt, reward, value, logp, action, entropy, by_control)):
                if not np.isfinite(np.asarray(x)).all():
                    raise ValueError("Non-finite PPO output on " + level)
            np.testing.assert_allclose(np.asarray(by_control).sum(-1), entropy, atol=1e-5)
            rows[level] = {
                "actor_and_env_seconds": elapsed,
                "action_shape": list(action.shape),
                "first_action": np.asarray(action)[0].tolist(),
                "first_log_prob": float(logp[0, 0]),
                "first_value": float(value[0, 0]),
                "valid_action_mask": np.asarray(mask)[0].tolist(),
                "entropy_sum_max_error": float(np.max(np.abs(np.asarray(by_control).sum(-1) - entropy))),
                "reward_mean": float(np.mean(np.asarray(reward))),
                "goal_count": int(np.sum(np.asarray(info["GoalR"]))),
                "done_count": int(np.sum(np.asarray(done))),
                "steps_per_env": int(np.min(np.asarray(next_state.timestep))),
                "obs_sha256": sha256(to_bytes(jax.tree.map(lambda x: x[0], obs))).hexdigest(),
                "next_obs_sha256": sha256(to_bytes(jax.tree.map(lambda x: x[0], nxt))).hexdigest(),
            }
    duration = median(r["actor_and_env_seconds"] for r in rows.values())
    return {
        "initial_params_sha256": sha256(to_bytes(train.params)).hexdigest(),
        "parameters": sum(x.size for x in jax.tree.leaves(train.params)),
        "trainer_updates_executed": int(train.step),
        "batch_size": n,
        "actor_and_env_median_seconds": duration,
        "projected_forward_days_per_scene": duration * (cfg["total_timesteps"] // n) / 86400,
        "scenes": rows,
    }


def run_reference(level, snapshot, profile="upstream"):
    """Run the full release schedule with a caller-supplied local checkpoint sink.

    This expensive entry point is deliberately separate from the CPU preflight.
    snapshot(completed_updates, runner_state) receives each complete upstream
    checkpoint block. The learner, RNG and evaluation branch are unchanged.
    """
    from contextlib import nullcontext
    import jax
    from experiments import ppo

    if not callable(snapshot):
        raise TypeError("An explicit checkpoint sink is required")
    cfg, params, static = make_config(level, profile)
    interval = cfg["checkpoint_save_freq"]
    if cfg["num_updates"] % interval:
        raise ValueError("Unexpected partial upstream checkpoint block")
    _, key = jax.random.split(jax.random.PRNGKey(cfg["seed"]))
    scope = gaussian_metrics() if profile == "matched" else nullcontext()
    # Keep use_wandb=True so the release computes evaluation and advances
    # its key as written. The SDK transport itself remains disabled.
    with scope, ppo.wandb.init(mode="disabled"):
        train = ppo.make_train(cfg, params, static, return_update_step_and_init_state=True)
        update, state = train(key)

        @jax.jit
        def block(state):
            return jax.lax.scan(update, state, None, interval)[0]

        for completed in range(interval, cfg["num_updates"] + 1, interval):
            state = jax.block_until_ready(block(state))
            jax.effects_barrier()
            snapshot(completed, state)
    return state
