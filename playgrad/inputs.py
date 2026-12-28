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
    return init_buffer(SimpleNamespace(windows=1, mirror_loss=0.), 1, 1, 1, 0, 1, ())["hist"].dtype == jnp.bfloat16


def observations(env, n=64, spread=.3):
    """Observations of reset states with random positions and velocities. No physics step is needed to find inputs that never change."""
    import jax
    k = jax.random.split(jax.random.PRNGKey(0), 3)
    state = env.batch_reset(k[0], n)
    ts = state.ts
    ts = ts._replace(qpos=ts.qpos + spread * jax.random.normal(k[1], ts.qpos.shape),
                     qvel=ts.qvel + spread * jax.random.normal(k[2], ts.qvel.shape))
    return np.asarray(jax.jit(lambda s: env.policy_obs(s)[0])(state._replace(ts=ts)))


def guard(env, name, eps=1e-8, strict=False):
    """The record for one task. Warns, or raises with strict, if this learner would train on distorted copies."""
    report = dict(check(observations(env), eps), copies_rounded=copies_are_rounded(), limit=LIMIT)
    report["distorted"] = report["copies_rounded"] and report["ratio"] > LIMIT
    if report["distorted"]:
        text = (f"{name}: training would see distorted inputs. {report['never_change_and_rounded']} of {report['inputs']} inputs never "
                f"change and do not survive rounding. After scaling the error is {report['ratio']:.2g} times the signal (limit {LIMIT}). "
                "Keep the regression copies in float32, see playgrad/inputs.py.")
        if strict:
            raise ValueError(text)
        warnings.warn(text, stacklevel=2)
    return report
