"""Warn before training when NablaPO's rounded regression copies would distort a task's observations.

NablaPO 0.1.1 acts on float32 observations and fits the actor to bfloat16 copies. A running normalizer divides an input that
never changes by about sqrt(eps), which turns its rounding error into a large one. See docs/stability-journal.md.
"""
import warnings

import numpy as np

# Error relative to signal. Training was unharmed at 0.003 (DMC) and harmed from 4.8 (Kinetix). Between them is untested, so warn early.
LIMIT = .01


def bf16(x):
    """float32 to bfloat16 and back, rounding to nearest even."""
    b = np.asarray(x, np.float32).view(np.uint32)
    return (((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


def check(obs, eps=1e-8):
    """obs: (states, inputs). Sizes are mean L2 norms after normalization, with the +-10 clip."""
    obs = np.asarray(obs, np.float32)
    mean, var = obs.astype(np.float64).mean(0), obs.astype(np.float64).var(0)
    fixed = np.ptp(obs, 0) == 0
    mean[fixed], var[fixed] = obs[0][fixed], 0.
    seen = lambda x: np.clip((x - mean) / np.sqrt(var + eps), -10, 10)  # noqa: E731
    x, error = seen(obs), seen(bf16(obs)) - seen(obs)
    size = lambda a: float(np.linalg.norm(a, axis=1).mean())  # noqa: E731
    return dict(inputs=obs.shape[1], never_change=int(fixed.sum()), never_change_and_rounded=int((fixed & (bf16(obs[0]) != obs[0])).sum()),
                signal=size(x), error=size(error), error_from_fixed=size(error[:, fixed]), ratio=size(error) / max(size(x), 1e-12))


def copies_are_rounded():
    """What the installed or patched learner really allocates."""
    from types import SimpleNamespace
    import jax.numpy as jnp
    from nablapo.core.targets import init_buffer
    buf = init_buffer(SimpleNamespace(windows=1, mirror_loss=0.), 1, 1, 1, 1, 1, ())
    return jnp.bfloat16 in (buf["hist"].dtype, buf["goal"].dtype)


def observations(built, n=64, spread=.3):
    """(states, inputs) the actor is fitted to: [history, goal] of reset states, with no physics step.

    A task that resets itself may always start in one state, so its positions and velocities are moved at random.
    Other tasks reset to random entries of their own library."""
    import jax
    import jax.numpy as jnp
    env, k = built.env, jax.random.split(jax.random.PRNGKey(0), 4)
    if built.space.kind == "env":
        state = env.batch_reset(k[0], n)
        ts = state.ts
        state = state._replace(ts=ts._replace(qpos=ts.qpos + spread * jax.random.normal(k[1], ts.qpos.shape),
                                              qvel=ts.qvel + spread * jax.random.normal(k[2], ts.qvel.shape)))
        parts = jax.jit(lambda s: env.policy_obs(s, k[3]))(state)
    else:
        from nablapo.core.windows import batched
        start = jax.random.choice(k[1], jnp.asarray(np.flatnonzero(np.asarray(built.space.valid))), (n,))
        f = batched(env, env.tables())
        parts = jax.jit(lambda: f["policy_obs"](f["reset"](jax.random.split(k[0], n), start), jax.random.split(k[3], n)))()
    return np.concatenate([np.asarray(p, np.float32) for p in parts], -1)


def guard(built, cfg, task, strict=False):
    """The record for any NablaPO task. Warns, or raises with strict, if this learner would train on distorted copies."""
    from nablapo.core.trainer import actor_spec_for
    spec = actor_spec_for(built.env, cfg, task.actor_family)
    name = f"{cfg.task.family} {getattr(cfg.task, 'env', '')}".strip()
    report = dict(copies_rounded=copies_are_rounded(), scaled_by_spread=bool(spec.input_norm), limit=LIMIT, distorted=False)
    if not report["copies_rounded"]:
        return dict(report, reason="the learner keeps full-precision copies")
    if not report["scaled_by_spread"]:  # rounding moves a value by at most 1/256 of itself, and nothing magnifies it
        return dict(report, reason="inputs are not divided by their measured spread", ratio_at_most=2 ** -8)
    try:
        report.update(check(observations(built), spec.input_norm_eps))
    except Exception as e:  # noqa: BLE001 - an unknown task must not pass silently
        text = f"{name}: could not check whether rounding distorts the inputs ({type(e).__name__}: {e})"
        report["distorted"] = None
    else:
        report["distorted"] = report["ratio"] > LIMIT
        text = (f"{name}: training would see distorted inputs. {report['never_change_and_rounded']} of {report['inputs']} inputs never "
                f"change and do not survive rounding. After scaling the error is {report['ratio']:.2g} times the signal (limit {LIMIT}). "
                "Train with full-precision copies: python -m playgrad.train_any --full-precision.")
    if report["distorted"] is not False:
        if strict:
            raise ValueError(text)
        warnings.warn(text, stacklevel=2)
    return report


def install(strict=False):
    """Check every task that this process trains, whatever its family. The result is saved in run.jsonl under task.inputs."""
    from nablapo.core.trainer import Trainer
    if getattr(Trainer.run, "guarded", False):
        return
    run = Trainer.run

    def guarded(self):
        build = self.task.build

        def checked(ctx):
            built = build(ctx)
            built.record["inputs"] = guard(built, self.cfg, self.task, strict)
            return built
        self.task.build = checked
        return run(self)
    guarded.guarded = True
    Trainer.run = guarded
