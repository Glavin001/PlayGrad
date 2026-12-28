"""Fast checks for rule-level transfer diagnostics. Full replay is a separate command."""

import numpy as np
import pytest

from playgrad.files import read, sha
from scripts.jointed_rules import DEST, MODES, ROOT, differences, pair_id


def test_contact_audit_compares_pairs_and_uses_selected_rows():
    assert pair_id(5, 4) == pair_id(4, 5)
    meta = {
        "update": np.array([0, 1220, 2440]),
        "tick": np.array([2, 7, 9]),
        "sub": np.array([0, 1, 0]),
    }
    left = np.array([[True, False], [False, True], [True, True]])
    right = np.array([[False, False], [True, False], [True, True]])
    delta = differences(left, right, [(0, 5), (0, 6)], meta, np.array([1, 2]))
    assert delta == {
        "rows": 1,
        "first": {"update": 1220, "tick": 7, "sub": 1, "pairs": [[0, 5], [0, 6]]},
        "pairs": {
            "(0, 5)": {"only_source": 0, "only_port": 1},
            "(0, 6)": {"only_source": 1, "only_port": 0},
        },
    }


@pytest.mark.parametrize(
    ("name", "bindings", "samples"), [("wheel", [0], 23009), ("arm", [0, 1], 19221)]
)
def test_provenance_and_coverage(name, bindings, samples):
    report = read(DEST / "results.json")
    assert report["sources"]["scripts/jointed_rules.py"] == sha(
        ROOT / "scripts/jointed_rules.py"
    )
    task = report[name]
    path = ROOT / "reports/official/drift" / task["job"] / "drift.json"
    assert sha(path) == task["archive"]
    rows = read(path)["checks"]
    assert len(rows) == 22
    assert task["source_pairs"] == task["port_pairs"]
    assert task["native"]["bindings"] == bindings
    assert not any(task["native"]["motor"]["motor_has_joint_limits"])
    assert not any(task["native"]["auto"])
    assert sum(m["samples"] for m in task["modes"].values()) == samples
    for mode in MODES:
        stats = task["modes"][mode]
        assert stats["samples"] == sum(row[mode]["steps"] for row in rows) * (
            1 if mode == "original" else 2
        )
        assert stats["bound_mismatches"] == 0
        for result, row in zip(task["episodes"], rows, strict=True):
            assert result["update"] == row["update"]
            assert result[mode] == row[mode]["outcome"]
        assert stats["delta_omega"]["abs_max"] < 5e-6
        assert stats["delta_omega_f32"]["abs_max"] < 5e-6
        assert stats["distance"]["abs_max"] < 1e-6
        assert (
            stats["port_precision_event_difference"]
            == stats["same_input_event_difference"]
            == 0
        )
        for key in ("same_input_pair_difference", "port_precision_pair_difference"):
            assert stats[key]["rows"] == int(name == "wheel" and mode != "original")
        if mode != "original":
            assert stats["decision_event_difference"] == 0
            assert stats["decision_reward"]["abs_max"] < 1e-6
    for result in task["episodes"]:
        assert (
            result["first_applied_difference"] is None
            or result["first_applied_difference"] > 1
        )
        if name == "wheel":
            k = task["moving_ids"].index(6) * 3 + 1
            assert [0, 6] in result["first_port_pairs"]
            assert result["first_open_q_delta"][k] == result["first_open_q_gap"] > 0.01
            assert result["first_open_v_delta"][k] == result["first_open_v_gap"] > 0.3
        else:
            assert not result["first_port_pairs"]
            assert result["first_open_q_gap"] > 0
