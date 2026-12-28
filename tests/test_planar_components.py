"""Quick offline checks of the isolated component timer."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from playgrad.planar import PlanarLevel
from scripts.planar_components import _profile, measure
from scripts.planar_probe import diagnostic


def test_component_pullback_materialization_and_protocol():
    engine = diagnostic(PlanarLevel("s/h2_one_wheel_car")).specialize()
    start = engine.reset(2)
    path = Path("reports/official/results/transfer-wheel-001/000000/native.npz")
    with np.load(path, allow_pickle=False) as data:
        action = jnp.asarray(data["actions"][:2])
    control = engine.level.controls(start.q, start.v, action, jnp)
    out, result = _profile(engine.integrate, (start.q, start.v, start.warm, control))
    assert result["finite"] and result["recorded_max_error"] == 0
    assert result["input_grad_peaks"][3] > 0 and result["input_grad_peaks"][2] == 0
    assert out[0].shape == start.q.shape
    for key in ("forward", "recorded_forward", "reverse"):
        row = result[key]
        assert len(row["warmup_s"]) == 2 and len(row["samples_s"]) == 7
        assert np.median(row["samples_s"]) == row["median_s"] > 0
    json.dumps(result, allow_nan=False)
    for bad in (np.zeros((21, 8, 6)), np.full((22, 8, 6), np.inf), np.ones((22, 8, 6)) * 2):
        with pytest.raises(ValueError, match="specialized"):
            measure(engine, bad)
