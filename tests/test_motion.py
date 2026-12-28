import numpy as np
import pytest

from playgrad.motion import compare
from playgrad.runtime import bindings, reset, step, THRUST


def test_paired_inventory(tmp_path):
    summary = compare(tmp_path/"motion.json")
    assert summary["pairs"] == 148
    assert summary["event_disagreements"] == 0


def test_native_commands():
    np.testing.assert_array_equal([bindings(i) for i in range(8)], np.repeat(np.eye(6)[:4], 2, axis=0)
                                  * np.tile([-1, 1], 4)[:, None])
    assert bindings(8) == [0.]*6
    assert bindings(9) == [0., 0., 0., 0., 1., 0.]
    assert bindings(10) == [0., 0., 0., 0., 0., 1.]
    assert bindings({"multi_discrete":[1,2,0,1,1,0]}) == [1.,-1.,0.,1.,1.,0.]
    state = reset(THRUST)
    assert step(THRUST, state, 9) == step(THRUST, state, {"multi_discrete":[0,0,0,0,1,0]})
    for bad in (11, -1, {}, {"multi_discrete":[0]*5+[2]}):
        with pytest.raises(ValueError):
            bindings(bad)
