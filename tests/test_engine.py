"""CPU-side contract tests. Only scripts/gpu_smoke.py tests the real CUDA steps."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad.engine import (Camera, Engine, batch_reset, check_codegen, color_ids, contact_event,
                             load_case, pair_products, ray_objects)
from playgrad.physics import Thrust, xml


def test_handoff_compiler():
    env = Thrust()
    model, scene, reset = load_case("fixtures")
    assert scene == env.scene and reset == env.reset()
    assert xml(scene) == xml(env.scene)
    plan = check_codegen(model)
    assert plan["generator"] == "forest" and "dk_ffi.cu" in plan["units"]
    assert plan["forward_unit"] + ".cu" in plan["units"]
    assert len(plan["units"]) > 2 and not plan["gpu_verified"]


def test_missing_device_fails():
    case = load_case("fixtures")
    assert jax.default_backend() == "cpu"
    with pytest.raises(RuntimeError, match="nabla_cuda"):
        Engine(*case)
    with pytest.raises(RuntimeError, match="nabla_cuda"):
        Camera(*case[:2])


def test_contact_order_and_padding():
    model, scene, _ = load_case("fixtures")
    products = pair_products(model, scene)
    blue = int(jnp.argmax(products == 2))
    red = int(jnp.argmax(products == 3))
    ids = jnp.array([[blue, red], [blue, -1], [red, -1], [-1, -1]])
    dist = jnp.array([[0., 0.], [-.01, 0.], [.01, 0.], [0., 0.]])
    np.testing.assert_array_equal(contact_event(ids, dist, products), [-1, 1, 0, 0])


def test_rays_geometry_and_colors():
    from nablaengine.sensors.raycore import ID_OBJECT
    model, scene, reset = load_case("fixtures")
    state = batch_reset(reset, 2)
    q = state.q.at[1, 2].set(jnp.pi/2)
    rows = jax.jit(lambda poses: ray_objects(model, poses))(q)
    assert rows.shape == (2, 7, 15)
    np.testing.assert_allclose(rows[0, 4:, :2], q[0].reshape(3, 3)[:, :2])
    np.testing.assert_allclose(rows[1, 4, 3:12], [0,-1,0, 1,0,0, 0,0,1], atol=1e-6)
    assert (rows[0, :5, 14] > 0).all() and (rows[0, 5:, 14] < 0).all()
    ids = jnp.array([-1, ID_OBJECT, ID_OBJECT+4, ID_OBJECT+5, ID_OBJECT+6])
    assert len(np.unique(color_ids(ids, scene), axis=0)) == 5
