"""Check the separate positive-control audit, including its actual solver boundary."""

import numpy as np
import pytest

from playgrad.files import read, sha
from scripts.kinetix_matrix_policy import schedules, signature
from scripts.positive_cases import AGENTS, PANEL, SOURCES, decode, pulses, targets
from scripts.positive_planar import (
    CAMERA,
    ROOT,
    check_reset,
    execute,
    original_schedules,
)


def test_decode_preserves_padded_prefix():
    raw = np.full((256, 20, 6), -1, np.int8)
    raw[:12] = [2, 1, 0, 2, 0, 1]
    actions, n = decode(raw)
    np.testing.assert_array_equal(n, np.full(20, 12))
    np.testing.assert_array_equal(actions[0, 11], [-1, 1, 0, -1, 0, 1])
    assert not actions[:, 12:].any()
    for bad in ([1, 0, 0, 0, 2, 0], [-1, 0, 1, 0, 1, 1], [-1] * 6):
        raw[7, 0] = bad
        with pytest.raises(ValueError, match="padding"):
            decode(raw)


def test_sfl_prefixes_reconstruct_the_published_action_digests():
    """Round-trip to the discrete SFL archives without needing their working directories."""
    roster = targets()
    files = {k: read(p)["agents"] for k, p in SOURCES.items()}
    source = read(ROOT / "inputs.json")
    assert len(roster) == 31
    with np.load(ROOT / "actions.npz", allow_pickle=False) as z:
        assert set(z.files) == set(roster)
        for name, locked_hash in roster.items():
            assert signature(schedules(name)) == locked_hash
            a = z[name]
            spec = source["levels"][name]
            assert a.shape == (100, 256, 6) and a.dtype == np.float32
            np.testing.assert_array_equal(a[80:], pulses())
            lengths = np.array(spec["available_decisions"])
            assert np.all(lengths[80:] == 256)
            for j, (label, agent) in enumerate((k, p) for k in SOURCES for p in AGENTS):
                sl = slice(j * 20, j * 20 + 20)
                block = a[sl].transpose(1, 0, 2)
                discrete = np.where(block < 0, 2, block).astype(np.int8)
                discrete[np.arange(256)[:, None] >= lengths[sl]] = -1
                expected = files[label][agent]["wins_by_id"][name]["actions_sha256"]
                assert signature(discrete) == spec["archived"][label + "/" + agent] == expected
                np.testing.assert_array_equal(decode(discrete)[0], a[sl])


def test_all_native_wins_accounted_for():
    audit = read(ROOT / "planar.json")
    assert audit["original_sha256"] == sha(ROOT / "original.json")
    assert audit["panel_sha256"] == sha(PANEL)
    bank = original_schedules(ROOT)
    assert set(bank) == set(audit["levels"]) == set(targets())
    for name, entries in bank.items():
        row = audit["levels"][name]
        assert row["original_wins"] == len(entries) == len(row["results"])
        for (source, index, commands, n, score), r in zip(entries, row["results"], strict=True):
            assert (source, index, n, score) == (
                r["source"],
                r["index"],
                r["original_steps"],
                r["original_return"],
            )
            assert r["actions_sha256"] == signature(commands)
            assert 1 <= r["planar_steps"] <= r["available"] == len(commands) <= 256
            assert r["outcome"] in ("prefix_end", "goal", "hazard", "timeout")
            assert r["same_goal_step"] == (r["outcome"] == "goal" and r["planar_steps"] == n)
        assert row["same_step"] == sum(x["same_goal_step"] for x in row["results"])
        assert row["shared"] == sum(x["outcome"] == "goal" for x in row["results"])
    for total, k in (
        ("original_positives", "original_wins"),
        ("shared_positives", "shared"),
        ("same_step_positives", "same_step"),
    ):
        assert audit[total] == sum(v[k] > 0 for v in audit["levels"].values())


def test_scalar_planar_positive():
    from playgrad.planar import PlanarLevel

    rows = read(ROOT / "planar.json")["levels"]
    _, name, i = min(
        (r["planar_steps"], name, i)
        for name, level in rows.items()
        for i, r in enumerate(level["results"])
        if r["same_goal_step"]
    )
    level = PlanarLevel(name)
    with np.load(CAMERA / "probes.npz", allow_pickle=False) as z:
        assert check_reset(level, z, name) == rows[name]["reset_qv_sha256"]
    actual = execute(level, *original_schedules(ROOT)[name][i])
    expected = rows[name]["results"][i].copy()
    assert actual.pop("planar_return") == pytest.approx(expected.pop("planar_return"), abs=1e-5)
    assert actual == expected


def test_native_sfl_recovery():
    from scripts.positive_sfl import live_wins

    original = read(ROOT / "live.json")
    scalar = read(ROOT / "live_planar.json")
    native = original["continuous"]
    name, controls = live_wins(ROOT)
    assert name == scalar["level"] == "l/h17_unicycle"
    assert scalar["source_sha256"] == sha("scripts/positive_sfl.py")
    assert scalar["base_sha256"] == sha(ROOT / "planar.json")
    assert scalar["live_sha256"] == sha(ROOT / "live.json")
    assert len(original["available_decisions"]) == 20
    assert original["discrete_wins"] == native["wins"]
    assert original["available_decisions"] == native["steps"]
    assert len(original["discrete_wins"]) == original["archived_win_count"]
    assert (
        original["archived_win_count"]
        == read("reports/kinetix_sfl_original.json")["agents"][original["agent"]]["wins_by_id"][name][
            "original"
        ]
    )
    with (
        np.load(ROOT / "live_commands.npz", allow_pickle=False) as src,
        np.load(ROOT / "actions.npz", allow_pickle=False) as cached,
    ):
        np.testing.assert_array_equal(src["commands"][:, 0], cached[name][:20, 0])
    assert len(controls) == len(native["wins"]) == scalar["original_wins"]
    for (_, i, a, n, score), r in zip(controls, scalar["results"], strict=True):
        assert (i, n, score) == (r["index"], r["original_steps"], r["original_return"])
        assert r["actions_sha256"] == signature(a)
        assert r["available"] == len(a) == original["available_decisions"][i]
        assert 1 <= r["planar_steps"] <= len(a)
        assert r["same_goal_step"] == (r["outcome"] == "goal" and r["planar_steps"] == n)
    assert scalar["same_step"] == sum(r["same_goal_step"] for r in scalar["results"])
    assert scalar["shared"] == sum(r["outcome"] == "goal" for r in scalar["results"])


def test_summary_includes_all_disagreements(tmp_path):
    from scripts.positive_planar_report import report

    for name in ("planar.json", "live_planar.json", "original.json", "live.json"):
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    report(tmp_path)
    for name in ("README.md", "summary.json"):
        assert sha(tmp_path / name) == sha(ROOT / name)
    summary = read(ROOT / "summary.json")
    assert set(summary["missing_shared_win"]).isdisjoint(summary["shared_examples"])
    assert set(summary["missing_shared_win"]) | set(summary["shared_examples"]) == set(targets())
    assert summary["same_step"] + len(summary["deviations"]) == summary["native_wins"]
    assert summary["shared_levels"] == len(summary["shared_examples"]) == 13
    records = read(ROOT / "planar.json")["levels"]
    live = read(ROOT / "live_planar.json")
    records[live["level"]] = live
    for name, r in summary["shared_examples"].items():
        assert r in records[name]["results"] and r["outcome"] == "goal"
