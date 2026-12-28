"""Audit original-cadence and high-frequency development results independently."""
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from playgrad.files import read
from scripts import dense_summary as ds


def test_consecutive_checks_clear_after_a_miss_and_do_not_extrapolate():
    clock = [u/10 for u in range(257)]
    wins = [25]*257
    for u in (0, 1, 3, 4, 5, 32, 64, 256):
        wins[u] = 26
    dense, grid = (ds.threshold(wins, clock, k) for k in (1,32))
    assert dense["first"]["update"] == grid["first"]["update"] == 0
    assert dense["sustained"]["decisions"] == 5*256
    assert grid["sustained"]["decisions"] == 64*256
    assert grid["passing"] == 4 and dense["passing"] == 8
    assert grid["longest_span_s"] == 6.4
    assert dense["longest_span_s"] == pytest.approx(.2)
    assert ds.threshold(wins, clock, 1, 27)["first"] is None
    assert ds.threshold(wins, clock, 1, 27)["sustained"] is None


@pytest.mark.parametrize("ppo", [False, True])
def test_clocks_use_decisions_and_detect_wrong_log_indices(ppo):
    key = "elapsed_s" if ppo else "wall_s"
    rows = [dict(update=i if ppo else i-1, env_steps=256*i, update_s=.1, **{key:i/10})
            for i in range(1,257)]
    clock = ds.log_clock(rows, ppo)
    assert clock[0] == 0 and clock[-1] == 25.6
    rows[0]["update"] += 1
    with pytest.raises(ValueError):
        ds.log_clock(rows, ppo)


def test_real_receipt_snapshot_and_unknown_and_posted_costs():
    run = ds.describe(Path("reports"), "nablapo", 92, {})
    assert run["status"] == "scored"
    assert run["posted_usd"] is None and 0 < run["estimate_usd"] < 1
    assert [p["wins"] for p in run["grid"]] == [8,0,0,0,27,0,0,0,17]
    assert run["peak"]["update"] == 130 and run["peak"]["wins"] == 32
    assert run["original"]["sustained"] is None
    assert run["dense"]["sustained"]["update"] == 116
    assert run["dense"]["longest"] == 20 and run["zero_wins"] == 182
    assert run["perfect"] == run["peak"]
    posted = {run["run"]:[dict(cost_usd=".013"),dict(cost_usd=".008")]}
    billed = ds.describe(Path("reports"), "nablapo", 92, posted)
    assert billed["posted_usd"] == pytest.approx(.021)
    assert billed["estimate_usd"] == run["estimate_usd"]


def test_missing_runs_are_excluded_and_unverified_scores_rejected(tmp_path):
    report = ds.build(tmp_path)
    assert len(report["rows"]) == 12
    assert not report["variability"] and "0/9" in ds.render(report)
    panel = tmp_path/"dense/ppo-92/dense.json"
    panel.parent.mkdir(parents=True)
    panel.write_text("{}")
    report = ds.build(tmp_path)
    assert len([r for r in report["rows"] if r["status"]=="invalid"]) == 1
    assert not report["variability"]


def test_complete_nine_plus_three_report(monkeypatch, tmp_path):
    source = ds.describe(Path("reports"),"nablapo",92,{})
    def inject(root, method, seed, posted):
        row = dict(deepcopy(source), method=method, seed=seed)
        row["final"]["wins"] = seed-92
        return row
    monkeypatch.setattr(ds,"describe",inject)
    report = ds.build(tmp_path)
    assert set(report["variability"]) == {"ppo","shac","nablapo","lr"}
    for values in report["variability"].values():
        assert values["n"] == values["dense_passes"] == 3
        assert values["final"]["sd"] == values["final"]["mean"] == 1
    md = ds.render(report)
    assert "9/9" in md and "3/3" in md
    chart = ET.fromstring(ds.chart(report))
    assert len(chart.findall("{http://www.w3.org/2000/svg}polyline")) == 12


def test_reject_edited_result_or_snapshot():
    root = Path("reports/modal/critic-replay-001")
    report = read("reports/critic-audit/dense.json")
    hashes = read(root/"receipt.json")["hashes"]
    report["stages"][1]["fresh"]["successes"] += 1
    with pytest.raises(ValueError,match="Unmatched score"):
        ds.validate(report, root/"task",hashes)
    hashes["task/ckpt/full_000001.npz"] = "bad"
    with pytest.raises(ValueError,match="Unverified checkpoint"):
        ds.validate(report, root/"task",hashes)
