import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad.files import read, sha
from playgrad.handoff import manifest
from playgrad.planar import PlanarLevel
from playgrad.planar_kernels import safe_norm, safe_angle
from scripts.kinetix_matrix import summarize, LIMITS
from scripts.planar_probe import diagnostic

ROOT = Path("reports/planar")


def test_fixed_panel_provenance_and_unmeasured_groups():
    short, long = [read(ROOT/name) for name in ("short.json", "long.json")]
    assert short["thresholds"] == LIMITS
    assert short["baseline"] == sha("reports/kinetix_matrix.json")
    for report in (short, long):
        assert report["backend"] == PlanarLevel.backend and not report["gpu_verified"]
        assert set(report["levels"]) == set(read("locks/inventory.json")["kinetix"])
        assert all(sha(path) == value for path, value in report["sources"].items())
    assert short["summary"] == summarize(short["levels"])
    assert short["summary"]["measured_pass"] == short["summary"]["terminal"] == 74
    assert short["summary"]["both_passed"] == 33
    assert short["summary"]["restore_checks"] == 2368
    assert long["summary"]["point_within_gate"] == long["summary"]["scalar_replays"] == 74
    assert not long["summary"]["scalar_failures"]
    assert all(r["status"] != "within_sample" or (r["shared_successes"] and
               max(map(abs, r["paired_95"])) <= .05) for r in long["levels"].values())


def test_impulses_and_discrete_replay():
    name = "m/h15_thrustshoot"
    level = PlanarLevel(name)
    assert not (level.model.npair or level.model.neq or level.model.ntendon)
    state = level.reset()
    sample = read(ROOT/"before-padding-repro.json")[0]
    assert sample["level"] == name
    for i, command in enumerate(sample["control"]):
        state = level.step(json.loads(json.dumps(state)), command)
        expected = np.array(sample["original"]["body"][i])
        np.testing.assert_allclose(np.column_stack([np.reshape(state[key], (-1, 3)) for key in ("q", "v")]),
                                   expected, atol=2e-3, rtol=2e-4)
    # Padding in the pinned reference aliases the last contact of each segment.
    n = len(level.layout.pairs[0])
    assert state["contact_impulses"][n-1] == state["contact_impulses"][2*n-1] == [0., 0.]
    assert level.step(state, command) == level.step(json.loads(json.dumps(state)), command)


def test_nan_free_degenerate_geometry_and_reset():
    for func in (safe_norm, lambda x: safe_angle(*x)):
        np.testing.assert_array_equal(jax.grad(func)(jnp.zeros(2)), [0., 0.])
    level = PlanarLevel("s/h2_one_wheel_car")
    batch = diagnostic(level).reset(2)
    assert batch.joint_impulses.shape == (2, level.fixed["num_joints"], 3)
    assert batch.contact_impulses.shape == (2, len(level.pairs), 2)
    np.testing.assert_array_equal(batch.q[0], batch.q[1])
    with pytest.raises(ValueError):
        level.step(level.reset(), [np.nan]*6)


def test_diagnostic_evidence_and_probe_isolation():
    paths = list((ROOT/"diagnostic").glob("*/*/probe.json"))
    assert len(paths) == 3
    for path in paths:
        data = read(path)
        assert data["backend"] == "cpu_free_step_numerical_diagnostic"
        assert data["motion"]["trace"] == sha(path.with_name("trace.npz"))
        assert data["motion"]["permutation"] and data["motion"]["event_misses"] == 0
        assert max(data["motion"]["peak"].values()) < 1e-4
        assert data["derivative"]["disconnected_peak"] == 0
        for row in data["derivative"]["rows"]:
            assert row["same_event"] and row["same_pairs"]
            assert row["absolute_error"] < .01*abs(row["reverse"])
    with pytest.raises(ValueError, match="isolated"):
        manifest(["s/h2_one_wheel_car"], planar=True, family_training=True)


def test_kinetix_planar_replay_and_comparison():
    from playgrad import runtime
    from playgrad.compare import comparison
    a = [0., 0., 0., 0., .25, 0.]
    b = [0., 0., 0., 0., .55, 0.]
    task = runtime.THRUST
    state = runtime.reset(task, backend=runtime.PLANAR)
    encoded = json.dumps(state)
    same = runtime.replay(task, state, [a, a])
    assert same == runtime.replay(task, json.loads(encoded), [a, a])
    assert all(s["backend"] == runtime.PLANAR for s in same)
    assert runtime.step(task, state, b)["v"] != same[0]["v"]
    assert comparison(task, state, a, b)
    assert encoded == json.dumps(state)
    with pytest.raises(ValueError, match="impulse"):
        runtime.step(task, dict(state, contact_impulses=[]), a)
    with pytest.raises(RuntimeError):
        runtime.reset(runtime.AIM, backend=runtime.PLANAR)
