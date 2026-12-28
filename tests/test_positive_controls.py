"""Check frozen schedules, all outcomes and scalar positive-control replays."""

from pathlib import Path

import numpy as np
import pytest

from playgrad import runtime
from playgrad.files import read, sha
from scripts.positive_controls import BASE, CASES, HORIZON, N, panel, signature
from scripts.positive_replay import BACKENDS, load

ROOT = Path("reports/positive-controls")


def test_frozen_actions_and_scope():
    selection = read(ROOT / "selection.json")
    assert selection["baseline_sha256"] == sha(BASE)
    assert len(CASES) == 32 and N == 48 and HORIZON == 256
    for name, actions in load(ROOT):
        assert read(BASE)["levels"][name]["shared_successes"] == 0
        expected, kind = panel(name)
        assert selection["levels"][name]["family"] == kind
        np.testing.assert_array_equal(actions, expected)
        assert actions.dtype == np.float32
        assert np.max(np.abs(actions)) <= 1 and np.min(actions[:, :, 4:]) >= 0
        assert len({signature(a) for a in actions}) == N
    with pytest.raises(ValueError, match="outside"):
        panel("s/h4_thrust_aim")


def test_all_pairs_and_misses_accounted_for():
    report = read(ROOT / "summary.json")
    assert report["selection_sha256"] == sha(ROOT / "selection.json")
    assert len(report["results_sha256"]) == 2 * len(CASES)
    assert report["episodes_per_engine"] == N * len(CASES)
    assert sorted(report["positives"] + report["misses"]) == list(CASES)
    for name, a in load(ROOT):
        expected = report["levels"][name]
        shared = np.ones(N, bool)
        for backend in BACKENDS:
            key = f"{backend}/{name}.json"
            assert report["results_sha256"][key] == sha(ROOT / key)
            outcome = read(ROOT / key)
            assert outcome["actions_sha256"] == signature(a)
            assert (
                len(outcome["won"])
                == len(outcome["steps"])
                == len(outcome["score"])
                == N
            )
            assert np.isfinite(outcome["score"]).all()
            assert min(outcome["steps"]) >= 1 and max(outcome["steps"]) <= HORIZON
            assert expected[backend + "_wins"] == sum(outcome["won"])
            shared &= outcome["won"]
        assert expected["both"] == np.flatnonzero(shared).tolist()
        assert bool(expected["both"]) == (name in report["positives"])
        assert bool(expected["example"]) == bool(expected["both"])


def test_scalar_replay_uses_frozen_schedule():
    report = read(ROOT / "summary.json")
    assert report["positives"]
    with np.load(ROOT / "actions.npz", allow_pickle=False) as z:
        for name in report["positives"]:
            result = report["levels"][name]
            desc = result["example"]
            path = ROOT / desc["trace"]
            assert sha(path) == desc["sha256"]
            trace = read(path)
            assert trace["schedule"] == result["both"][0]
            controls = z[name][trace["schedule"]]
            assert trace["schedule_sha256"] == signature(controls)
            np.testing.assert_array_equal(
                trace["actions"], controls[: trace["port_steps"]]
            )
            task = trace["task"]
            assert task == "kinetix/" + name
            assert trace["state"] == runtime.reset(task)
            final = runtime.replay(task, trace["state"], trace["actions"])[-1]
            assert final["terminated"] and final["event"] == 1
            assert final["step"] == trace["port_steps"] == desc["port_steps"]
            assert final["score"] == pytest.approx(trace["port_score"], abs=1e-6)
            for which in BACKENDS:
                results = read(ROOT / which / (name + ".json"))
                assert results["won"][trace["schedule"]]
                assert results["steps"][trace["schedule"]] == trace[which + "_steps"]
