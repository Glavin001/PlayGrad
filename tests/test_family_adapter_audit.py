import numpy as np
import pytest

from playgrad.family_task import FamilyTask
from playgrad.files import read, sha
from scripts.family_adapter_audit import (BATCH, EPS, HORIZON, audit, summarize)


def test_native_inventory_and_network_shapes():
    report = read("reports/family-adapter.json")
    package = read("reports/families.json")["levels"]
    assert report["backend"] == "mujoco_cpu"
    assert report["objective"] == "kinetix_native"
    assert [t.name for t in FamilyTask.reward_terms] == ["native"]
    assert report["config_sha256"] == sha("configs/small.toml")
    assert set(report["levels"]) == set(read("locks/inventory.json")["kinetix"])
    assert report["summary"]["total"] == report["summary"]["compatible"] == 74
    for name, row in report["levels"].items():
        assert row["compatible"] and row["active"] == package[name]["active"]
        assert row["live_steps"] == BATCH + (HORIZON-1)*(BATCH-2)
        assert row["forced_event"] in (1, -1) and row["timeout"] == 256
        assert row["reset"]["shared_velocities"] == 0
        assert row["reset"]["training"] == 128 and row["reset"]["evaluation"] == 33
        assert row["reset"]["max_anchor_velocity_error"] < 1e-10
        assert set(row["controls"]) == set(map(str, row["active"]))
        n = len(row["active"])
        d = 4*row["goal_pairs"]+5*row["moving_bodies"]
        common = (d+1)*32+33*32
        assert row["dimensions"] == dict(observation=d, action=n, actor_parameters=common+33*n,
                                         critic_parameters=common+33, actor_normalizer=2*d)
        for tick in row["policy_trace"]:
            assert len(tick["action"]) == n and np.isfinite(tick["native"])
            for i, u in enumerate(tick["command"]):
                if i not in row["active"]:
                    assert u == 0.
                else:
                    x = np.clip(tick["action"][row["active"].index(i)], -1., 1.)
                    assert u == pytest.approx(x if i<4 else (x+1)*.5, abs=1e-6)
    actual = summarize(report["levels"])
    for key, value in actual.items():
        expected = report["summary"][key]
        assert (sorted(value) == sorted(expected)) if isinstance(value, list) else value == expected


def test_h4_real_cpu_native_reward():
    row = audit("s/h4_thrust_aim")
    assert row["active"] == [4]
    signal = row["controls"]["4"]
    assert signal["force_jacobian_l2"] > 0 and signal["observation_max"] > 0
    assert signal["first_native_reward"] == 0
    assert signal["first_observed_reward_decision"] == 2
    assert row["policy_trace"][0]["native"] == 0
    assert row["forced_event"] == 1


def test_joint_limit_is_directional_not_a_dead_motor():
    record = read("reports/family-adapter.json")["levels"]
    for name in ("l/grasp_easy", "l/grasp_hard"):
        channel = record[name]["controls"]["3"]
        assert channel["force_jacobian_l2"] <= EPS
        assert channel["negative_force_jacobian_l2"] > EPS
        assert channel["observation_max"] > EPS
