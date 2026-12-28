"""Compare the opt-in JAX sweep to planar.solve on archived command tapes."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad.families import inputs
from playgrad.planar import PlanarLevel, schedule, solve
from playgrad.planar_static import batch_ids, make_solver
from scripts.planar_probe import diagnostic


@pytest.mark.parametrize("size", [1, 16, 18, 32, 39, 48, 60])
def test_inverse_interleaved_schedule(size):
    active = np.random.default_rng(size).random((12, size)) > 0.4
    active[0] = False
    active[1] = True
    active[2, -1] = True
    order = jax.vmap(batch_ids)(active)
    for row, groups in zip(active, order, strict=True):
        for i, batch in enumerate(np.asarray(schedule(jnp.asarray(row), 0))):
            valid = batch[batch >= 0]
            np.testing.assert_array_equal(valid[row[valid]], np.flatnonzero((groups == i) & row))
            np.testing.assert_array_equal(np.sort(valid), np.flatnonzero(groups == i))


def _sample(level, slug):
    path = Path("reports/official/drift") / f"transfer-{slug}-001" / "000000.npz"
    with np.load(path, allow_pickle=False) as data:
        actions = data["original_actions"][:23]
    state = level.reset()
    rows = []
    for i, u in enumerate(actions):
        if i in (0, 1, 18, 19, 22):
            rows.append(
                [state[key] for key in ("q", "v", "warm", "joint_impulses", "contact_impulses")]
                + [u]
            )
        state = level.step(state, u)
    return tuple(jnp.float32(x) for x in zip(*rows, strict=True))


@pytest.mark.parametrize("name,slug", [("s/h2_one_wheel_car", "wheel"), ("m/arm_left", "arm")])
def test_coupled_action_gradients_and_impulses(name, slug):
    level = PlanarLevel(name)
    engine = diagnostic(level)
    samples = _sample(level, slug)
    assert np.any(samples[3]) and np.any(samples[4])
    direction = jnp.float32(np.random.default_rng(613).normal(size=level.model.nv))
    ids = level.ids

    def evaluate(fn):
        def decision(q, v, warm, jc, cc, command):
            def pack(fixed, value):
                return jnp.asarray(fixed).at[ids].set(value.reshape(-1, 3))

            tape = []
            for _ in range(level.fixed["frame_skip"]):
                ctrl = level.controls(q, v, command, jnp)
                qf, vf, warm = engine.integrate(q[None], v[None], warm[None], ctrl[None])
                dx, speed, jc, cc, active = fn(
                    level.device_layout,
                    pack(level.pose, q),
                    pack(level.speed, v),
                    pack(level.speed, vf[0]),
                    jc,
                    cc,
                )
                tape.append(active)
                q, v = level.clip(qf[0] + dx[ids].ravel(), speed[ids].ravel(), jnp)
                warm = warm[0]
            return v @ direction, (q, v, jc, cc, jnp.stack(tape))

        compiled = jax.jit(jax.vmap(jax.value_and_grad(decision, argnums=5, has_aux=True)))
        (_, values), g = jax.device_get(compiled(*samples))
        return (*values, g)

    expected = evaluate(solve)
    actual = evaluate(make_solver(level))
    assert actual[4].any()
    assert np.isfinite(actual[-1]).all()
    active = inputs(level)[0]
    assert np.all(np.max(abs(actual[-1][:, active]), axis=0) > 0)
    np.testing.assert_array_equal(actual[-1][:, sorted(set(range(6)) - set(active))], 0)
    for i, (new, old) in enumerate(zip(actual, expected, strict=True)):
        if i == 4:
            np.testing.assert_array_equal(new, old)
        else:
            np.testing.assert_allclose(new, old, atol=1e-5, rtol=1e-5)
