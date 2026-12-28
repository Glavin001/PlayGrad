from pathlib import Path
import numpy as np
import pytest
from playgrad.files import read
from scripts.projected_steps import LEVELS, HORIZONS, RADIUS, aggregate, commands, contrasts, inputs


def test_projection_sign_and_no_move():
    values=contrasts(np.array([2.,3.,4.]),np.array([-5.,-6.,-7.]),np.array([1.,-1.,0.]))
    np.testing.assert_array_equal(values["ascent"],[2.,-6.,0.])
    np.testing.assert_array_equal(values["opposite"],[-5.,3.,0.])
    np.testing.assert_array_equal(values["random"],[2.,3.,4.])
    with pytest.raises(ValueError):
        contrasts(1.,0.,np.array([np.nan]))


def test_displacements_are_paired_and_equal_norm():
    for name in LEVELS:
        data=inputs(name)
        x=commands(data)
        for i,h in enumerate(HORIZONS):
            plus,minus=x[1+i*2:3+i*2]
            np.testing.assert_array_equal(plus[:,h:],x[0,:,h:])
            np.testing.assert_array_equal(minus[:,h:],x[0,:,h:])
            np.testing.assert_allclose(plus+minus,2*x[0],atol=1e-7)
            np.testing.assert_allclose(np.linalg.norm(plus-x[0],axis=(1,2)),RADIUS,atol=2e-7)


def test_native_projections():
    root=Path("reports/projected")
    results=aggregate(root)
    assert results==read(root/"summary.json")
    for level in results["levels"].values():
        for backend in ("original","port"):
            for row in level[backend]["records"].values():
                assert row["samples"]==100
                assert all(v["up"]+v["down"]+v["flat"]==100 for v in row["moves"].values())
                if row["horizon"]==1:
                    assert row["gpu_zero"]==row["moves"]["ascent"]["flat"]==100
