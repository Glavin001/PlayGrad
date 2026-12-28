"""One synchronized 512 x 8 physical-window timing. Never starts a trainer.

Call measure(engine, actions) after initializing the measured engine, in that
model's process. Supply the same 22 deployment tapes as planar_bridge.gradients.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

# Pinned NablaPO configs/bench/default.toml and its resolved defaults.
WORLDS, HORIZON, GAMMA, UPDATES = 512, 8, 0.99, 24414


def _window(engine):
    # The released rollout checkpoint-rematerializes each scan body. Use
    # supplied physical commands, preserving the solver and both impulse caches.
    def step(state, u):
        after = engine.step(state, u)
        return after, (after.reward, after.event)

    def objective(start, commands):
        final, (reward, event) = jax.lax.scan(jax.checkpoint(step), start, commands)
        discounts = jnp.float32(GAMMA) ** jnp.arange(HORIZON)
        loss = -jnp.mean(jnp.sum(reward * discounts[:, None], axis=0))
        return loss, (final, event)

    return jax.value_and_grad(objective, argnums=1, has_aux=True)


def measure(engine, actions):
    """Time one compiled open-loop physical VJP at the full release batch size."""
    actions = np.asarray(actions, np.float32)
    if (
        actions.shape != (22, HORIZON, 6)
        or not np.isfinite(actions).all()
        or (abs(actions) > 1).any()
    ):
        raise ValueError("Expected 22 normalized eight-command deployment tapes")
    starts = engine.reset(WORLDS)
    batch = actions[np.arange(WORLDS) % len(actions)]
    commands = jax.device_put(np.ascontiguousarray(batch.swapaxes(0, 1)))
    jax.block_until_ready((starts, commands))

    t0 = time.perf_counter()
    exe = jax.jit(_window(engine)).lower(starts, commands).compile()
    compile_s = time.perf_counter() - t0
    times = []
    for _ in range(9):
        start = time.perf_counter()
        out = jax.block_until_ready(exe(starts, commands))
        times.append(time.perf_counter() - start)
    (value, (final, event)), grad = jax.device_get(out)
    finite = all(np.isfinite(x).all() for x in jax.tree.leaves((value, final, grad)))
    events = int((event != 0).any(axis=0).sum())
    median = float(np.median(times[2:]))
    return {
        "backend": getattr(engine, "backend", "cpu_free_step_numerical_diagnostic"),
        "device": jax.devices()[0].device_kind,
        "worlds": WORLDS,
        "horizon": HORIZON,
        "gamma": GAMMA,
        "remat": True,
        "compile_s": compile_s,
        "warmup_s": times[:2],
        "samples_s": times[2:],
        "median_s": median,
        "decisions_per_s": WORLDS * HORIZON / median,
        "physics_only_scaled_s": median * UPDATES,
        "last_finite": bool(finite),
        "last_event_worlds": events,
        "last_loss": float(value) if finite else None,
        "last_grad_abs_max": float(abs(grad).max()) if finite else None,
        "scope": "Round-robin copies of 22 archived reset windows. Discounted native loss and its physical command VJP. "
        "No within-window reset, policy, critic, optimizer, observation, evaluation or checkpoint I/O. "
        "Scaling the median by 24414 is a workload comparison, not a full-training prediction.",
    }
