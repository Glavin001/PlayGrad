from collections import namedtuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad import inputs
from playgrad.inputs import bf16, check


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


TS, State = namedtuple("TS", "qpos qvel"), namedtuple("State", "ts index")


class Env:
    """Four inputs that vary and one that never does."""
    def __init__(self, constant):
        self.constant = constant

    def batch_reset(self, key, n):
        return State(TS(jnp.zeros((n, 2)), jnp.zeros((n, 2))), jnp.zeros(n))

    def policy_obs(self, s):
        return jnp.concatenate([s.ts.qpos, s.ts.qvel, jnp.full((len(s.ts.qpos), 1), self.constant)], 1), None


def test_guard_speaks_up_only_when_the_learner_rounds(monkeypatch, recwarn):
    assert inputs.copies_are_rounded()  # the installed release
    assert not inputs.guard(Env(1.5), "exact")["distorted"] and not recwarn
    with pytest.warns(UserWarning, match="1 of 5 inputs never change"):
        assert inputs.guard(Env(5.2), "bad")["distorted"]
    with pytest.raises(ValueError, match="distorted"):
        inputs.guard(Env(5.2), "bad", strict=True)
    monkeypatch.setattr(inputs, "copies_are_rounded", lambda: False)
    assert not inputs.guard(Env(5.2), "fixed learner", strict=True)["distorted"]
