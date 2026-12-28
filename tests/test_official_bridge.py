"""Kinetix original fixtures versus the six-binding, pre-reset TaskEnv."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from nablapo.core.windows import batched

from playgrad.files import read, sha
from playgrad.official_bridge import OfficialControl, bound_actions, last_pairs
from playgrad.planar import PlanarLevel
from scripts.official_bridge import obs_test, probes
from scripts.official_bridge_sources import audit
from scripts.planar_probe import diagnostic

ROOT = Path("reports/official/bridge")
H4 = "s/h4_thrust_aim"


def test_contract_citations_and_original_hashes():
    report = read(ROOT / "sources.json")
    assert audit() == report
    assert {"required_adapter", "upstream", "historical_choice", "bridge"} == {
        r["kind"] for r in report["records"]
    }
    original = read(ROOT / "original/index.json")
    saved = read(ROOT / "checks.json")
    assert len(saved["checks"]) == 4
    assert set(saved["checks"]) == set(original["files"])
    assert original["capture"] == sha("reference/official_bridge.py")
    assert all(sha(path) == digest for path, digest in saved["source"].items())
    assert all(
        sha(ROOT / "original" / r["file"]) == r["sha256"]
        for r in original["files"].values()
    )
    t = saved["transitions"]
    assert t["labels"] == [
        "cold",
        "warm",
        "timeout",
        "goal",
        "hazard",
        "simultaneous",
        "goal_at_limit",
    ]
    assert t["reward_max_abs"] < 3e-6 and max(t["fields_max_abs"].values()) < 2e-5
    assert t["mujoco_max_abs"] < 2e-5
    g = t["gradients"]
    np.testing.assert_allclose(g["detached_vjp"], g["original_jvp"], atol=1e-8)
    assert g["original_jvp"][:2] == [0, 0] and g["original_jvp"][2] > 0
    assert g["live_vjp"][1] != 0 and g["live_vjp"][2] == pytest.approx(
        g["original_jvp"][2]
    )
    n = t["nabla"]
    first = n["td_lambda_first"]
    assert first[2] == pytest.approx(t["reward"][2] + n["gamma"] * n["value"])
    assert first[3:] == [1, -1, -1, 1]
    obj = n["objective_by_mask_after_done"]
    assert obj["false"] - obj["true"] == pytest.approx(5 / 7 * n["gamma"] * n["value"])


def test_typed_observations_and_control_units():
    engine = diagnostic(PlanarLevel(H4))
    with np.load(ROOT / "original/0.npz", allow_pickle=False) as x:
        report = obs_test(engine, x)
    assert report["symbolic_flat"]["width"] == 140
    assert report["symbolic_flat_padded"]["fields"][0]["shape"] == (6, 41)
    assert len(report["symbolic_entity"]["fields"]) == 11
    env = OfficialControl(engine)
    np.testing.assert_array_equal(env.action_scale, np.ones(6))
    assert env.limit == 256 and env.dt == pytest.approx(1 / 30)
    actions = jnp.zeros((5, 6)).at[:, 4].set(jnp.array([-1.0, -0.1, 0, 0.25, 2.0]))
    np.testing.assert_array_equal(
        bound_actions(engine.level, actions)[:, -1], [0, 0, 0, 0.25, 1]
    )
    with pytest.raises(ValueError):
        bound_actions(engine.level, jnp.zeros(1))
    with pytest.raises(ValueError):
        OfficialControl(engine, mode="pixels")


def test_binding_state_and_masks():
    engine = diagnostic(PlanarLevel(H4))
    env = OfficialControl(engine, "symbolic_entity")
    f = batched(env, {})
    with np.load(ROOT / "original/0.npz", allow_pickle=False) as x:
        state = probes(env, x)
        actions = jnp.array(x["actions"])
        run = jax.jit(f["step"])
        nxt = run(state, actions)
        reward, _ = f["reward"](state, nxt, actions)
        np.testing.assert_allclose(reward, x["reward"], rtol=0, atol=3e-6)
        np.testing.assert_array_equal(f["terminated"](nxt), [0, 0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(f["truncated"](nxt), [0, 0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(
            f["terminated"](nxt) | f["truncated"](nxt), x["done"]
        )
        np.testing.assert_array_equal(nxt.scene.event > 0, x["info_GoalR"])
        np.testing.assert_array_equal(nxt.scene.distance[2:], -1.0)
        obs = jax.jit(jax.vmap(env.observe))(nxt)
        np.testing.assert_array_equal(obs.attention_mask, x["after_attention_mask"])
        restored = f["restore"](env.compact(nxt))
        for a, b in zip(jax.tree.leaves(nxt), jax.tree.leaves(restored), strict=True):
            np.testing.assert_array_equal(a, b)
        again = run(restored, actions)
        np.testing.assert_array_equal(again.scene.q[2:], nxt.scene.q[2:])
        np.testing.assert_array_equal(f["reward"](restored, again, actions)[0][2:], 0.0)
        bad = state._replace(
            scene=state.scene._replace(q=state.scene.q.at[0, 0].set(jnp.nan))
        )
        assert f["terminated"](run(bad, actions))[0]


def test_final_manifold_union():
    level = PlanarLevel(H4)
    n = len(level.layout.pairs[0])
    tape = (
        jnp.zeros((3, 2, len(level.pairs)), bool)
        .at[0, 0, 0]
        .set(True)
        .at[1, 1, 0]
        .set(True)
        .at[2, 1, n]
        .set(True)
    )
    pairs = last_pairs(level, tape)
    assert not pairs[0].any()
    assert pairs[1].sum() == 2
    np.testing.assert_array_equal(pairs[1], pairs[2])
