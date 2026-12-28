import numpy as np
import pytest

from playgrad.edge import (BRANCHES, Edge, FRICTIONS, HORIZON, LEDGE, PROBE, STARTS,
                           SUPPORT, action, rollout, sensitivity)
from playgrad.files import read
from playgrad.levels import Level


def test_counterfactuals_and_replay():
    assert set(BRANCHES.values()).isdisjoint(SUPPORT)
    report = read("reports/edge.json")
    assert len(report["scenarios"]) == 6
    for friction in FRICTIONS:
        for start in STARTS:
            level = Edge(start, friction)
            row = report["scenarios"][f"{start}/{friction}"]
            parent = row["snapshot"]
            assert parent == level.reset()
            for name in reversed(BRANCHES):
                result = rollout(level, parent, BRANCHES[name])
                assert parent == level.reset()
                expected = start == "rolling" or (name == "strong" and start == "stationary")
                record = row["branches"][name]
                assert expected == result["outcome"] == record["outcome"]
                assert (result["dropped_at"] is not None) == expected
                assert result["crossed_at"] == record["crossing"] == record["discontinuity_at"]
                if expected:
                    i = result["crossed_at"]
                    assert result["frames"][i-1][3] < LEDGE <= result["frames"][i][3]
                    assert i < result["dropped_at"] <= HORIZON
                assert len(result["frames"]) == HORIZON+1
    assert report["scenarios"]["stationary/low"]["branches"]["strong"]["crossing"] < \
        report["scenarios"]["stationary/high"]["branches"]["strong"]["crossing"]


def test_shared_bindings_and_signed_distance():
    level = Edge()
    parent = level.reset()
    assert Level.reset(level)["q"] == parent["q"]
    q, v = np.asarray(parent["q"]), np.asarray(parent["v"])
    for push in (-.5, 0., .5):
        expected = [16.*push, 0., 0., 0., 0., 0.]
        np.testing.assert_allclose(level.controls(q, v, action(push)), expected, atol=1.e-12)
    strong = BRANCHES["strong"]
    run = rollout(level, parent, strong)
    probe = sensitivity(level, parent, strong, run)
    assert probe["stable"] and probe["slope"] < -1.
    assert PROBE < run["crossed_at"]
    assert sensitivity(level, parent, 0., rollout(level, parent, 0.))["slope"] == 0.
    with pytest.raises(ValueError):
        level.step(parent, 1.5)


def test_codegen_and_gpu_replay_contract():
    import jax
    import jax.numpy as jnp
    from playgrad.engine import batch_reset
    from scripts.edge_gpu import check, simulate
    from playgrad.edge import PULSE

    # Exercise real source generation without loading a CUDA library.
    for start in ("stationary", "blocked"):
        level = Edge(start)
        plan = check(level)
        assert plan["codegen"]["generator"] == "forest"
        assert not plan["codegen"]["gpu_verified"]
        assert plan["model_sha256"] == read("reports/edge.json")["scenarios"][start+"/low"]["model_sha256"]

    # This deliberately simple integrator tests the pulse, scan and adjoint wiring only.
    class MockEngine:
        def reset(self, n):
            return batch_reset(Level.reset(level), n)

        def step(self, state, command):
            return state._replace(q=state.q.at[:, 3].add(command[:, 4]-command[:, 5]))

    def gap(push):
        q, _ = simulate(MockEngine(), push, PULSE+2)
        return LEDGE-q[-1, :, 3]

    pushes = jnp.array([-.2, .35])
    np.testing.assert_allclose(jax.jit(gap)(pushes), LEDGE-level.reset()["q"][3]-PULSE*pushes, atol=1e-5)
    np.testing.assert_allclose(jax.grad(lambda a: gap(a).sum())(pushes), [-PULSE]*2)
