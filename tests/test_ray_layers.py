"""Kinetix source-order camera. All ray casts use the pinned CPU replay shim."""

from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from playgrad.files import read
from playgrad.levels import Level
from scripts import ray_layers as layers

REPORT = Path("reports/ray-layers/layers.json")


def test_source_priority_ignores_walls_and_object_row_permutation():
    shapes = np.array([7, 0, 1, 4, 6])
    hits = np.array(
        [[[0, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 1], [0, 1, 0, 0], [0, 0, 1, 0]]], bool
    )
    for order in (np.arange(5), np.array([4, 1, 3, 2, 0])):
        np.testing.assert_array_equal(
            layers.ordered_hits(hits[:, order], shapes[order], 4), [[0, 7, 7, -1]]
        )


@pytest.fixture(scope="module")
def cast():
    return layers.audit.host_cast()


@pytest.mark.parametrize(
    "name",
    [
        layers.H9,
        "l/h6_lorry",
        "l/hard_cartpole_wheels",
        "m/arm_hard",
        "l/mjc_half_cheetah",
    ],
)
def test_single_cast_matches_painter_and_keeps_dynamics(cast, name):
    import jax
    import jax.numpy as jnp
    from nablaengine.sensors import jax_rays

    from playgrad.engine import Camera, ray_objects

    level = Level(name)
    with np.load(layers.ROOT / "native.npz") as poses:
        records = poses[name + "-poses"]
    model = level.model
    positions = model.geom_pos.copy()
    q = jnp.asarray(records[:, :, :3].reshape(len(records), -1))
    with patch("playgrad.engine.require_cuda"), patch.object(jax_rays, "setup"):
        legacy = Camera(model, level.scene)
        camera = Camera(model, level.scene, source_layers=True)
        assert legacy.layer_z is None and camera.layer_z is not None
        with pytest.raises(ValueError, match="floor"):
            Camera(model, level.scene, source_layers=True, floor_last=False)
        np.testing.assert_array_equal(
            legacy.pack(q), ray_objects(model, q)[:, legacy.order, :]
        )
        packed = np.asarray(jax.jit(camera.pack)(q))
        reference = np.asarray(ray_objects(model, q))[:, camera.order, :]
        np.testing.assert_allclose(
            packed[:, :, :2], reference[:, :, :2], rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            packed[:, :, 3:], reference[:, :, 3:], rtol=1e-5, atol=1e-6
        )
        assert camera.shape_ids == sorted(camera.shape_ids)
        assert not set(camera.shape_ids).intersection({1, 2, 3})
        assert np.all((packed[:, :, 2] > -8.0) & (packed[:, :, 2] < 2.0))
    rgb = layers.source_replay(level, records, cast)
    assert (
        sha256(rgb.tobytes()).hexdigest()
        == read(REPORT)["source_layers_rgb_sha256"][name]
    )
    np.testing.assert_array_equal(model.geom_pos, positions)
    controls = dict(layers.ray_modes(level, records, cast))
    difference = np.any(rgb != controls["layers_grid"], axis=3).sum((1, 2))
    assert difference.tolist() == read(REPORT)["different_pixels_vs_ordered_masks"].get(
        name, [0] * 9
    )
    if name == layers.H9:
        assert not np.array_equal(rgb[0], controls["tie_only"][0])


def test_archived_layers_keep_absences_and_same_threshold():
    data = read(REPORT)
    assert data["levels"] == 74 and data["poses"] == 666 and not data["device_rerun"]
    assert set(data["source_layers_rgb_sha256"]) == set(layers.audit.catalog())
    modes = data["results"]
    assert modes["floor_last"]["all"]["outside"] == 105
    assert modes["tie_only"]["h9_goal"]["port"]["pixels"] == 117
    for key in ("layers_grid", "source_layers"):
        report = modes[key]
        assert (report["fixed"], report["added"]) == (105, 0)
        assert (
            report["all"]["outside"] == report["all"]["visibility_disagreements"] == 0
        )
        assert report["all"]["both"] == 2012
        assert report["all"]["p95"] < 0.01
        assert report["h9_goal"]["error"] < 0.01
        assert [
            (name, t, role, err) for name, t, role, _, err in report["exceptions"]
        ] == [(layers.H9, t, "player", None) for t in range(5, 9)]
