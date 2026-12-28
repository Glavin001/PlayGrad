import numpy as np

from playgrad.files import read, sha
from playgrad.levels import Level
from scripts.kinetix_matrix import LIMITS, agreement, error, run_cpu, summarize
from scripts.kinetix_matrix_cases import SHORT, short
from scripts.kinetix_matrix_long import paired
from scripts.kinetix_matrix_policy import STRATA, schedules, signature


def test_short_evidence_and_fixed_scales():
    report = read("reports/kinetix_matrix.json")
    assert set(report["levels"]) == set(read("locks/inventory.json")["kinetix"])
    assert report["scripts_sha256"] == sha("scripts/kinetix_matrix_cases.py")
    assert report["thresholds"] == LIMITS == dict(smooth=.01, contact=.05, agreement=.95, reset=1e-5)
    stats = summarize(report["levels"])
    assert stats == report["summary"]
    assert stats["paired_traces"] == stats["restore_checks"] == 74*32
    assert stats["reset_pass"] == stats["clock_pass"] == stats["terminal"] == stats["timeout"] == 74
    assert stats["failed_runs"] == 0
    assert 0 < stats["contact"]["passed"] < stats["contact"]["measured"] < 74
    assert 0 < stats["smooth"]["passed"] < stats["smooth"]["measured"] < 74
    for item in report["levels"].values():
        for key in ("smooth", "contact"):
            group = item[key]
            if group:
                assert group["passed"] == (max(group["p95"].values()) <= LIMITS[key] and
                                           (key != "contact" or group["event_agreement"] >= LIMITS["agreement"]))


def test_reproduce_short_boundary_and_minimal_failure():
    repro = read("reports/kinetix_matrix_repro.json")
    level = Level(repro["level"])
    state = level.reset()
    for command in repro["control"]:
        state = level.step(state, command)
    body = np.column_stack([np.reshape(state[k], (-1, 3)) for k in ("q", "v")])
    np.testing.assert_allclose(body, repro["cpu"]["body"][-1], atol=1e-7)
    assert error(level, body, repro["original"]["body"][-1]).max() > LIMITS[repro["mode"]]
    cpu, restores = run_cpu(level, short(level.level_id))
    assert restores == SHORT
    assert cpu["time"][-2, 0] == level.params["max_timesteps"]
    assert cpu["done"][-2:, 0].all() and not cpu["valid"][-2:, 1:].any()
    assert agreement(("success", 2), ("success", 3))
    assert not agreement(("success", 2), ("success", 4))
    assert not agreement(("success", 3), ("failure", 3))


def test_long_confidence_and_no_positive_control():
    name = "s/h4_thrust_aim"
    actions = schedules(name)
    assert actions.shape == (100, 256, 6)
    assert sorted(i for a, b in STRATA.values() for i in range(a, b)) == list(range(100))
    assert np.unique(actions[:, :, 4], axis=0).shape[0] == 100
    assert (actions[:, :, 4:] >= 0).all() and np.max(abs(actions)) <= 1.
    empty = dict(actions_sha256=signature(actions), steps=[256]*100, outcome=[0]*100, calibration_max_abs=0.)
    row = paired(name, empty, empty)
    assert row["status"] == "no_shared_success"
    assert row["paired_95"] == [0., 0.]
    matched = dict(empty, outcome=[1]*30+[0]*70)
    assert paired(name, matched, matched)["status"] == "within_sample"
    different = paired(name, empty, matched)
    assert different["delta"] == -.3 and different["status"] == "outside_gate"
    assert different["original_only"] == list(range(30))


def test_long_evidence_keeps_unsolved_and_discordant_pairs():
    report = read("reports/kinetix_matrix_long.json")
    summary = report["summary"]
    assert set(report["levels"]) == set(read("locks/inventory.json")["kinetix"])
    assert report["policy_sha256"] == sha("scripts/kinetix_matrix_policy.py")
    assert report["threshold"] == .05
    assert summary["completed"] == summary["scalar_replays"] == 74
    assert summary["episodes_per_engine"] == 7400
    assert not summary["scalar_failures"] and not summary["execution_errors"]
    assert not report["pending"]
    assert summary["statuses"]["outside_gate"] > 0 and summary["statuses"]["no_shared_success"] > 0
    for row in report["levels"].values():
        a, b = row["port_success_mask"], row["original_success_mask"]
        assert len(a) == len(b) == 100
        assert row["delta"] == (a.count("1")-b.count("1"))/100
        assert row["port_only"] == [i for i in range(100) if a[i] > b[i]]
        assert row["original_only"] == [i for i in range(100) if a[i] < b[i]]
        assert row["shared_successes"] == sum(x == y == "1" for x, y in zip(a, b, strict=True))
        assert row["point_within_gate"] == (abs(row["delta"]) <= .05)
        assert row["scalar_check"]["terminal_match"]
        assert row["scalar_check"]["position_max_abs"] <= 1e-5
        if row["status"] == "within_sample":
            assert row["shared_successes"] and max(map(abs, row["paired_95"])) <= .05
