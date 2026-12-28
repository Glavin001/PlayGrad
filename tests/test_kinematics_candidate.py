import json

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.joint_impulses import ProjectedLevel, FreeFlightLevel, prepare, initial_impulses
from playgrad.levels import Level
from playgrad.motion import ACTIONS
from scripts.diagnose_motion import peak


def test_no_double_constraints_and_two_decision_replay():
    with np.load("fixtures/motion.npz") as oracle:
        for name in ("l/mjc_hopper", "l/mjc_walker"):
            for cls in (ProjectedLevel, FreeFlightLevel):
                level = cls(name)
                assert level.model.neq == level.model.ntendon == 0
                assert not level.model.opt.gravity.any()
                state = level.reset()
                rows = []
                for _ in range(2):
                    state = level.step(json.loads(json.dumps(state)), ACTIONS["mixed"])
                    rows.append(np.column_stack([np.reshape(state[k], (-1, 3)) for k in ("q", "v")]))
                assert max(peak(level, oracle[name][1], np.stack(rows))) < 1.e-6
                assert np.linalg.norm(state["joint_impulses"]) > 0.


def test_coupled_contact_and_pass_through():
    for name in ("l/car_launch", "s/h4_thrust_aim"):
        level, original = FreeFlightLevel(name), Level(name)
        nxt = level.step(level.reset(), ACTIONS["mixed"])
        expected = original.step(original.reset(), ACTIONS["mixed"])
        for key in ("q", "v"):
            np.testing.assert_allclose(nxt[key], expected[key], atol=1.e-10)
        if level.joints:
            assert level._model_for_pose(level.reset()["q"]) is level.coupled.model
            assert expected["contacts"]


def test_jax_projection_batch_and_reverse_gradient():
    level = ProjectedLevel("l/mjc_hopper")
    state = level.reset()
    q, v = [np.asarray(state[k]) for k in ("q", "v")]
    action = np.asarray(ACTIONS["mixed"])
    cache = initial_impulses(level)

    def one(a):
        return prepare(level, jnp.asarray(q), jnp.asarray(v), a, jnp.asarray(cache), jnp)

    actions = np.stack((action, action*.7))
    trial = jax.jit(jax.vmap(one))(jnp.asarray(actions))
    for i, a in enumerate(actions):
        expected = prepare(level, q, v, a, cache)
        for x, y in zip(trial, expected, strict=True):
            np.testing.assert_allclose(x[i], y, rtol=8.e-5, atol=1.e-5)

    def loss(a):
        return one(a)[1][-1]

    grad = np.asarray(jax.jit(jax.grad(loss))(jnp.asarray(action)))
    h = 1.e-5
    numeric = np.array([(prepare(level, q, v, action+e, cache)[1][-1]
                         -prepare(level, q, v, action-e, cache)[1][-1])/(2*h)
                        for e in h*np.eye(6)])
    assert np.linalg.norm(numeric) > .1
    np.testing.assert_allclose(grad, numeric, rtol=2.e-3, atol=1.e-4)
    assert np.isfinite(jax.grad(loss)(jnp.zeros(6))).all()


def test_cached_projection_reproduces_two_substeps_and_serialization():
    level = ProjectedLevel("l/mjc_hopper")
    state = level.reset()
    a = np.asarray(ACTIONS["mixed"])
    q, v = (np.asarray(state[k]) for k in ("q", "v"))
    cache = initial_impulses(level)
    for _ in range(level.fixed["frame_skip"]):
        q, v, cache = prepare(level, q, v, a, cache)
        q, v = level.clip(q+v*level.params["dt"], v)
    stepped = level.step(state, a)
    for name, expected in (("q", q), ("v", v), ("joint_impulses", cache)):
        np.testing.assert_allclose(stepped[name], expected, rtol=1.e-10, atol=1.e-12)
    assert level.step(json.loads(json.dumps(stepped)), a) == level.step(stepped, a)
    assert state == level.reset()
