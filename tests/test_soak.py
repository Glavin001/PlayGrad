"""Bounded probes for snapshot transfer, intervention and failure reporting."""

import json
from copy import deepcopy

import pytest

from playgrad import runtime
from scripts import soak


def small_case(task):
    data = soak.generate(task, count=2, horizon=3)
    data["mode"] = "replay"
    return json.loads(soak.encoded(data))


def test_fresh_worker_and_stress_fill(tmp_path):
    game = "player1/base_3d_drive"
    path = tmp_path / "report.json"
    assert soak.run([runtime.THRUST, game], 2, 3, 31, path)
    result = json.loads(path.read_text())
    assert result["status"] == "passed"
    for suite, task in (("kinetix", runtime.THRUST), ("player1", game)):
        summary = result["suites"][suite]
        assert summary["steps"] == 31
        assertion = summary["replay"][task]
        assert len({fork["snapshot"] for fork in assertion["forks"]}) == 2
        assert all(f["baseline"] == f["changed"] == 3 for f in assertion["forks"])
        if suite == "kinetix":
            assert all(assertion["controls"].values())
            assert assertion["solver"]["warnings"] == 0
            assert (
                assertion["solver"]["substeps"]
                == assertion["steps"] * runtime.level(task).fixed["frame_skip"]
            )


def test_detect_nonfinite_nested_state():
    with pytest.raises(FloatingPointError):
        soak.check_finite({"records": [{"amplitude": float("inf")}]})
    with pytest.raises(ValueError):
        soak.encoded({"state": float("nan")})


def test_reference_drift_reports_first_decision():
    data = small_case("player1/base_3d_drive_lane")
    data["episodes"][0]["states"][2]["rng"] ^= 1
    result = soak.verify(data)
    assert result["status"] == "failed"
    assert "fork 1 baseline step 0" in result["error"]
    assert "rng" in result["error"]


def test_parent_mutation_cannot_pass(monkeypatch):
    data = small_case("player1/base_3d_drive")
    step = runtime.step

    def bad(task, s, a):
        nxt = step(task, s, a)
        s["score"] += 1
        return nxt

    monkeypatch.setattr(runtime, "step", bad)
    assert soak.verify(data)["status"] == "failed"


def test_changed_only_nondeterminism(monkeypatch):
    data = small_case("player1/base_3d_movement")
    step = runtime.step
    counter = 0

    def drift(task, s, a):
        nonlocal counter
        nxt = step(task, s, a)
        if a.get("mouse", {}).get("dx") == 225:
            counter += 1
            nxt["score"] += counter
        return nxt

    monkeypatch.setattr(runtime, "step", drift)
    result = soak.verify(data)
    assert result["status"] == "failed" and "changed replay" in result["error"]


def test_native_clock_boundary_and_diagnostic_restoration():
    import mujoco

    task = runtime.THRUST
    original = mujoco.mj_step
    s = runtime.reset(task)
    s["step"] = runtime.level(task).params["max_timesteps"] - 1
    saved = deepcopy(s)
    row = {"steps": 0, "terminations": 0, "truncations": 0, "contact_steps": 0}
    with soak.diagnostics(task, row):
        trajectory = soak.rollout(task, s, [[0.0] * 6] * 4, row)
    assert len(trajectory) == 1 and trajectory[0]["truncated"]
    assert row["truncations"] == 1
    assert s == saved and mujoco.mj_step is original
    with pytest.raises(ValueError), soak.diagnostics(task, row):
        soak.rollout(task, s, [[float("nan")] * 6], row)
    assert mujoco.mj_step is original


def test_overlapping_bodies_are_diagnosed():
    task = "kinetix/l/pr"
    s = runtime.reset(task)
    # Stress the solver with all moving bodies on one point.
    for i in range(0, len(s["q"]), 3):
        s["q"][i : i + 2] = [2.0, 2.0]
    row = {"steps": 0, "terminations": 0, "truncations": 0, "contact_steps": 0}
    with soak.diagnostics(task, row):
        result = soak.transition(task, s, [0.0] * 6, row)
    assert result["contacts"] and row["solver"]["max_contacts"] >= 10
    assert row["solver"]["warnings"] == 0
    soak.check_finite(result)


def test_committed_scope():
    from playgrad.files import read

    report = read("reports/soak.json")
    assert report["status"] == "passed"
    ids = set(runtime.TASKS) | set(runtime.LEVELS)
    for suite in ("kinetix", "player1"):
        group = report["suites"][suite]
        expected = {task for task in ids if task.startswith(suite + "/")}
        assert expected == set(group["replay"]) == set(group["additional"])
        rows = list(group["replay"].values()) + list(group["additional"].values())
        assert sum(row["steps"] for row in rows) == group["steps"] >= 100_000
        for row in rows:
            assert row["status"] == "passed"
            if suite == "kinetix":
                assert row["solver"]["warnings"] == 0
        for row in group["replay"].values():
            assert len({f["snapshot"] for f in row["forks"]}) == 10
            assert all(
                0 < f["baseline"] <= 32 and 0 < f["changed"] <= 32 for f in row["forks"]
            )
