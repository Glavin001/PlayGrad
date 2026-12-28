"""Synchronized component costs on a warm, physically active deployment substep.

This is a diagnostic of the existing specialized PlanarStepper. Never starts a
trainer or changes the integration model. All calls use the same input batch.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from scripts.planar_speed import HORIZON, WORLDS


def _sample(engine, commands):
    """Choose the first substep of a decision so no split of trace_step is needed."""
    state = engine.reset(WORLDS)
    run = jax.jit(engine.trace_step)
    stats = []
    best = None
    for i in range(HORIZON):
        after, tape = run(state, commands[i])
        active = np.asarray(tape[:, 0]) & engine.level.physical
        warm = np.any(np.asarray(state.contact_impulses) != 0, axis=-1)
        joints = np.any(np.asarray(state.joint_impulses) != 0, axis=(1, 2))
        if np.asarray(after.event).any():
            raise ValueError("A terminal decision would invalidate the timing prefix")
        score = (
            int(((active & warm).any(1) & joints).sum()),
            int(active.any(1).sum()),
            int(active.sum()),
        )
        stats.append(score)
        if best is None or score > best[0]:
            best = score, i, state, active
        state = after
    score, i, state, active = best
    if not score[0]:
        raise ValueError("No physical contact with both active warm starts")
    return (
        state,
        commands[i],
        active,
        {
            "decision": i,
            "substep": 0,
            "warm_contact_worlds": score[0],
            "physical_contact_worlds": score[1],
            "physical_contact_slots": score[2],
            "candidates": stats,
        },
    )


def _timed(fn, *args):
    """Separate tracing/lowering/compilation and synchronize every invocation."""
    jax.block_until_ready(args)
    t0 = time.perf_counter()
    exe = jax.jit(fn).lower(*args).compile()
    compile_s = time.perf_counter() - t0
    times = []
    for _ in range(9):
        t0 = time.perf_counter()
        out = jax.block_until_ready(exe(*args))
        times.append(time.perf_counter() - t0)
    return out, {
        "compile_s": compile_s,
        "warmup_s": times[:2],
        "samples_s": times[2:],
        "median_s": float(np.median(times[2:])),
    }


def _profile(fn, args, *, mask=False):
    """Materialize a pullback once, then pass its saved arrays as device inputs."""
    plain, forward = _timed(fn, *args)

    def linearize(*xs):
        # The final boolean manifold labels do not receive a cotangent.
        def differentiable(*values):
            out = fn(*values)
            return out[:-1] if mask else out

        return jax.vjp(differentiable, *xs)

    (primal, pullback), recorded = _timed(linearize, *args)
    rng = np.random.default_rng(613)
    cot = tuple(jax.device_put(rng.standard_normal(x.shape).astype(np.float32)) for x in primal)
    grad, reverse = _timed(lambda pb, g: pb(g), pullback, cot)
    saved = jax.tree.leaves(pullback)
    leaves = jax.device_get((plain, primal, grad))
    finite = all(np.isfinite(x).all() for x in jax.tree.leaves(leaves))
    result = {
        "forward": forward,
        "recorded_forward": recorded,
        "reverse": reverse,
        "saved_leaves": len(saved),
        "saved_leaf_bytes": int(sum(x.nbytes for x in saved)),
        "finite": bool(finite),
        "recorded_max_error": max(
            float(np.max(abs(x - y), initial=0.0)) for x, y in zip(leaves[0], leaves[1])
        )
        if finite
        else None,
        "input_grad_peaks": [float(np.max(abs(x), initial=0.0)) for x in leaves[2]]
        if finite
        else None,
    }
    return plain, result


def measure(engine, commands):
    """Profile the two exact component functions on a shared 512-lane input."""
    commands = np.asarray(commands, np.float32)
    if (
        commands.shape != (22, HORIZON, 6)
        or not np.isfinite(commands).all()
        or (np.abs(commands) > 1).any()
        or not getattr(engine, "backend", "").endswith("_static")
    ):
        raise ValueError("Expected a specialized engine and 22 normalized eight-command tapes")
    batch = commands[np.arange(WORLDS) % len(commands)]
    t0 = time.perf_counter()
    state, u, active, sample = _sample(
        engine, jax.device_put(np.ascontiguousarray(batch.swapaxes(0, 1)))
    )
    level = engine.level
    ctrl = level.controls(state.q, state.v, u, jnp)

    def pack(fixed, x):
        return (
            jnp.broadcast_to(jnp.asarray(fixed), (WORLDS, *fixed.shape))
            .at[:, level.ids]
            .set(x.reshape(WORLDS, -1, 3))
        )

    (_, vf, _), free = _profile(engine.integrate, (state.q, state.v, state.warm, ctrl))
    solver = jax.vmap(engine.solve, in_axes=(None, 0, 0, 0, 0, 0))
    args = (
        pack(level.pose, state.q),
        pack(level.speed, state.v),
        pack(level.speed, vf),
        state.joint_impulses,
        state.contact_impulses,
    )
    outputs, constraints = _profile(
        lambda *args: solver(level.device_layout, *args), args, mask=True
    )
    separate = np.asarray(outputs[-1]) & level.physical
    sample["physical_mask_differences"] = int((separate != active).sum())
    return {
        "level": level.level_id,
        "backend": engine.backend,
        "device": jax.devices()[0].device_kind,
        "worlds": WORLDS,
        "elapsed_s": time.perf_counter() - t0,
        "sample": sample,
        "free": free,
        "constraints": constraints,
        "scope": "Round-robin 512 copies of 22 eight-decision tapes. Candidates are the first substep of each decision. "
        "Choose lexicographic maximum (worlds with a warm physical contact and nonzero joint cache, physical contact worlds, physical slots), earliest tie. "
        "Forward is inference. Recorded forward creates VJP residuals. Reverse consumes saved device arrays and fixed unit-Gaussian cotangents (seed 613). "
        "Free inputs q/v/warm/ctrl. Constraint inputs pose/incoming/free/joint cache/contact cache. "
        "Isolated JIT boundaries include dispatch, residual materialization and synchronization. The sum is not the fused rematerialized window time.",
    }
