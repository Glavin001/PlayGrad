import jax
import numpy as np

from scripts.input_check import bf16, check


def test_rounding_matches_jax():
    x = np.concatenate([np.random.default_rng(0).normal(size=5000) * 7, [5.2, -4.8, 0., 1.]]).astype(np.float32)
    np.testing.assert_array_equal(bf16(x), np.asarray(jax.lax.reduce_precision(x, 8, 7)))


def test_fixed_inputs_are_the_problem():
    varying = np.random.default_rng(1).normal(size=(500, 5))
    safe = check(varying)
    exact = check(np.concatenate([varying, np.full((500, 3), 1.5)], 1))  # 1.5 survives rounding
    bad = check(np.concatenate([varying, np.full((500, 3), 5.2)], 1))
    assert safe["ratio"] < .01 and exact["ratio"] < .01 and exact["never_change"] == 3
    assert bad["never_change_and_rounded"] == 3 and bad["ratio"] > 1
