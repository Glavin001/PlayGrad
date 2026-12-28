"""Check the expanded panel independently of JAX, MuJoCo and native installs."""

import numpy as np
import pytest

from playgrad.files import read, sha
from playgrad.procedural.partition import seed_for
from scripts.procedural_controls import CONTROLS, HORIZON
from scripts.procedural_expanded import OUT, N
from scripts.procedural_expanded_report import OLD, STAGES, check_prefix, contributions


def test_difference_direction_and_cancellation():
    row = {
        "port": {"wins": 3},
        "paired": {"wins": 2},
        "independent": {"wins": 4},
        "independent_solve_tv": 0.125,
        "tv_passed": False,
        "independent_delta_95": [-0.3, 0.1],
    }
    check = contributions(row, 8)
    assert check["paired_solver"] == 0.125
    assert check["between_native_pools"] == -0.25
    assert check["overall"] == -0.125
    assert not check["interval_within_tolerance"]
    row["independent_solve_tv"] = 0.01
    with pytest.raises(ValueError):
        contributions(row, 8)


def test_prefix_mismatch_is_visible(tmp_path):
    old, new = tmp_path / "old.npz", tmp_path / "new.npz"
    for path, hashes, events in ((old, ["a"], [1]), (new, ["a", "b"], [-1, 1])):
        np.savez(
            path,
            port_events=events,
            port_hashes=hashes,
            heldout_hashes=hashes,
            oracle_hashes=["x", "y"][: len(events)],
        )
    check = check_prefix(new, old, 1)
    assert not check["same"]
    assert check["changed"] == {"port_events": [0]}


def test_complete_fixed_panel():
    summary = read(OUT / "summary.json")
    assert summary["count"] == N == 1024
    assert summary["episodes"] == N * 27
    assert summary["unchanged_prefix"]
    assert sha(OUT / "protocol.md") == summary["sources"][str(OUT / "protocol.md")]
    assert summary["report_script"] == sha("scripts/procedural_expanded_report.py")
    assert {(e["size"], e["stage"]) for e in summary["timings"]} == {
        (size, stage) for size in "sml" for stage in STAGES
    }
    assert all(
        e["n"] == N and e["elapsed_seconds"] > 0 and len(e["cpus"]) <= 3
        for e in summary["timings"]
    )
    passed = within = total_invalid = 0
    for size in "sml":
        report = read(OUT / f"{size}-controls.json")
        path = OUT / f"{size}-scores.npz"
        row = summary["sizes"][size]
        assert row["archive"] == sha(path) == report["traces"]
        assert check_prefix(path, OLD / path.name, 128) == row["prefix"]
        assert report["episodes_per_policy"] == report["exact_paired_resets"] == N
        assert set(report["policies"]) == set(CONTROLS)
        old = read(OLD / f"{size}-controls.json")
        assert old["traces"] == row["prefix"]["old_sha256"]
        rng = np.random.default_rng(seed_for(size, "heldout", 0, "dynamics"))
        indices = rng.integers(N, size=(2000, N))
        with np.load(path, allow_pickle=False) as traces:
            early = []
            for label in ("port", "heldout", "oracle"):
                events, steps, rewards = (
                    traces[label + "_" + k] for k in ("events", "steps", "rewards")
                )
                assert events.shape == steps.shape == (N, 3)
                assert np.isin(events, (-1, 0, 1)).all()
                assert rewards.shape == (N, 3, HORIZON) and np.isfinite(rewards).all()
                assert ((steps > 0) & (steps <= HORIZON)).all()
                for index, policy_index in np.argwhere(
                    (events == 0) & (steps < HORIZON)
                ):
                    early.append(
                        {
                            "split": label,
                            "index": int(index),
                            "policy": int(policy_index),
                            "step": int(steps[index, policy_index]),
                        }
                    )
                assert (rewards[np.arange(HORIZON) >= steps[..., None]] == 0).all()
            assert early == row["invalid"]
            total_invalid += len(early)
            for i, policy in enumerate(CONTROLS):
                cell = report["policies"][policy]
                assert (
                    contributions(old["policies"][policy], 128)
                    == row["baseline"][policy]
                )
                assert contributions(cell, N) == row["policies"][policy]
                a, b, c = (
                    traces[label + "_events"][:, i]
                    for label in ("port", "heldout", "oracle")
                )
                assert cell["disagreement_indices"] == np.flatnonzero(a != b).tolist()
                for x, key in ((a, "port"), (b, "paired"), (c, "independent")):
                    assert cell[key]["wins"] == (x == 1).sum()
                    assert cell[key]["losses"] == (x == -1).sum()
                    split = {
                        "port": "port",
                        "paired": "heldout",
                        "independent": "oracle",
                    }[key]
                    invalid = sum(
                        e["policy"] == i and e["split"] == split for e in early
                    )
                    assert cell[key]["invalid_early_end"] == invalid
                    assert cell[key]["timeouts"] == (x == 0).sum() - invalid
                for x, y, key in (
                    (a, b, "paired_bootstrap_95"),
                    (a, c, "independent_delta_95"),
                    (b, c, "native_solver_delta_95"),
                ):
                    diff = (x == 1).astype(np.int8) - (y == 1)
                    lo, hi = np.quantile(diff[indices].mean(axis=1), (0.025, 0.975))
                    np.testing.assert_allclose(cell[key], [lo, hi])
                tv = abs((a == 1).mean() - (c == 1).mean())
                assert cell["independent_solve_tv"] == tv
                assert cell["tv_passed"] == (tv <= 0.05)
                passed += int(tv <= 0.05)
                lo, hi = cell["independent_delta_95"]
                within += int(lo >= -0.05 and hi <= 0.05)
    assert total_invalid == summary["invalid_early_ends"]
    if total_invalid:
        (retry,) = [row for row in summary["timings"] if row.get("retry")]
        assert retry["retry_script"] == sha("scripts/procedural_native_early.py")
        assert retry["first_attempt"]["log"] == sha(OUT / "native-stop.txt")
    assert passed == summary["cells_passed"]
    assert within == summary["intervals_within_tolerance"]


def test_recovery_keeps_original_native_transition():
    import ast
    from pathlib import Path

    def functions(name):
        tree = ast.parse(Path(name).read_text())
        return {
            node.name: ast.dump(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name in ("observed", "episode")
        }

    original = functions("scripts/procedural_controls.py")
    assert sorted(original) == ["episode", "observed"]
    assert original == functions("scripts/procedural_native_early.py")


def test_invalid_end_is_separate_from_timeout_without_excluding_rows(tmp_path):
    from scripts.procedural_expanded_report import separate_invalid

    archive = tmp_path / "scores.npz"
    data = {}
    for label in ("port", "heldout", "oracle"):
        data[label + "_events"] = np.zeros((4, 3), np.int8)
        data[label + "_steps"] = np.full((4, 3), HORIZON)
    data["oracle_steps"][3, 2] = 19
    np.savez_compressed(archive, **data)
    report = {
        "episodes_per_policy": 4,
        "policies": {
            name: {
                k: {"timeouts": 4, "wins": 0} for k in ("port", "paired", "independent")
            }
            for name in CONTROLS
        },
    }
    assert separate_invalid(report, archive) == [
        {"split": "oracle", "policy": 2, "index": 3, "step": 19}
    ]
    row = report["policies"]["alternating"]
    assert row["independent"] == {"timeouts": 3, "wins": 0, "invalid_early_end": 1}
    assert row["worst_case_solve_tv"] == 0.25


def test_native_invalid_terminal_state_inspection():
    info = read(OUT / "early-inspection.json")
    assert info["diagnostic"] == sha("reference/procedural_early.py")
    assert (
        info["total_invalid"] == read(OUT / "summary.json")["invalid_early_ends"] == 1
    )
    (row,) = info["rows"]
    assert row["same_rewards"] and row["replay_step"] == row["step"] == 44
    assert row["event"] == row["replay_event"] == 0
    assert row["seed"] == seed_for("l", "oracle", row["index"])
    assert row["policy_name"] == CONTROLS[row["policy"]] == "idle"
    with np.load(OUT / "l-scores.npz", allow_pickle=False) as data:
        assert row["reset_hash"] == data["oracle_hashes"][row["index"]]
        assert row["step"] == data["oracle_steps"][row["index"], row["policy"]]
    assert {".polygon.position", ".circle.velocity", ".joint.acc_impulse"} <= row[
        "nan_indices"
    ].keys()
