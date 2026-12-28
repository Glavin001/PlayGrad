"""Independent controller derivatives and the full named-level lowering contract."""
import json

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.files import read
from playgrad.levels import Level


def test_named_levels_preserve_links_and_respond():
    for name in read("locks/inventory.json")["kinetix"]:
        level = Level(name)
        model = level.model
        assert len(level.active) == model.ngeom
        assert 3*len(level.moving) == model.nv == model.nu
        assert model.neq == sum(1+int(j["is_fixed_joint"]) for j in level.joints)
        assert model.ntendon == sum(j["motor_has_joint_limits"] and not j["is_fixed_joint"]
                                    for j in level.joints)
        s = level.reset()
        a = [.7]*6
        ctrl = level.controls(np.array(s["q"]), np.array(s["v"]), np.array(a))
        assert np.isfinite(ctrl).all(), name
        assert np.any(ctrl), name
        nxt = level.step(s, a)
        assert nxt["step"] == 1 and s["step"] == 0
        json.dumps(nxt, allow_nan=False)


def test_shared_binding_equal_opposite_torques():
    level = Level("m/h1_car_left")
    initial = level.reset()
    q, v = np.array(initial["q"]), np.array(initial["v"])
    action = np.array([.5, 0., 0., 0., 0., 0.])
    torques = level.controls(q, v, action)[2::3]
    assert torques[level.slots[4]] < 0
    assert torques[level.slots[6]] > 0 and torques[level.slots[7]] > 0
    np.testing.assert_allclose(torques.sum(), 0., atol=1e-12)
    np.testing.assert_array_equal(level.controls(q, v, -action)[2::3], -torques)


def test_binding_jacobians_before_simulation():
    # JAX derivatives here cover the force law alone. Native MuJoCo stepping is forward-only.
    a = np.array([.3, -.4, .4, .4, .6, .7])
    for name in ("m/h1_car_left", "m/h10_thrust_right_easy"):
        level = Level(name)
        initial = level.reset()
        q, v = np.array(initial["q"]), np.array(initial["v"])
        derivative = jax.jacrev(lambda u: level.controls(jnp.array(q), jnp.array(v), u, jnp))
        h = .001
        expected = np.stack([(level.controls(q, v, a+h*delta)-level.controls(q, v, a-h*delta))/(2*h)
                             for delta in np.eye(6)], axis=-1)
        assert np.linalg.norm(expected) > 0
        np.testing.assert_allclose(derivative(jnp.asarray(a)), expected, rtol=1e-5, atol=1e-5)


def test_linked_snapshot_branch():
    level = Level("l/gears")
    snapshot = level.step(level.reset(), [0.]*6)
    one = level.step(snapshot, [.75]*6)
    other = level.step(snapshot, [-.75]*6)
    assert one == level.step(json.loads(json.dumps(snapshot)), [.75]*6)
    assert other["v"] != one["v"]
