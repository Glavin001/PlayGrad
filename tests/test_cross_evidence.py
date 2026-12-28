
import pytest
from playgrad.files import read
from scripts.cross_evidence import completed, verify
from scripts.transfer_panel import ROOT, LARGE, JOBS, check_lock, verify_episode


def test_protocol_and_original_tapes():
    lock = check_lock()
    assert set(lock["runs"]) == set(JOBS)
    assert all(set(r["checkpoints"]) == {"initial","final"} for r in lock["runs"].values())
    summary = read(ROOT/"summary.json")
    assert summary["total"] == 128
    assert summary["incompatible"] == sorted(k for k in lock["levels"] if k.startswith("l/"))
    results = verify(ROOT)
    assert results == read(ROOT/"evidence.json")
    assert not results["idle_named"]
    assert sum(r["tested"] for r in results["named"].values()) == 59
    assert sum(r["final"] for r in results["named"].values()) == 15
    assert sum(len(r["retained"]) for r in results["named"].values()) == 4
    assert sum(len(r["disjoint"]) for r in results["named"].values()) == 10
    assert results["random"]["s"]["unique_policies"] == 5
    for size, panel in results["random"].items():
        for job, row in panel["runs"].items():
            assert size == lock["runs"][job]["level"][0]
            assert row["initial"] + row["gained"] - row["lost"] == row["final"]
            assert row["retained"] <= min(row["source"], row["final"])
    extra = verify(LARGE)
    assert extra == read(LARGE/"evidence.json")
    assert not extra["idle_named"]
    assert read(LARGE/"summary.json")["total"] == 80
    assert not set(summary["incompatible"]).intersection(read(LARGE/"summary.json")["incompatible"])
    large = extra["named"]["transfer-large-001"]
    assert (large["tested"],large["initial"],large["final"],large["source"]) == (39,1,2,0)
    assert len(large["disjoint"]) == 2
    assert extra["random"]["l"]["runs"]["transfer-large-001"]["retained"] == 9


def test_reject_changed_stage_and_nonconstant_repeats():
    job, task = JOBS[0], "s/h4_thrust_aim"
    row = check_lock()["runs"][job]
    with pytest.raises(ValueError, match="identity"):
        verify_episode(ROOT/"episodes"/job/task/"initial", task, "final", row, read(ROOT/"layouts.json")[task])
    metric = read(ROOT/"procedural/s"/job/"final.json")["metrics"]
    metric["wins_by_level"][0] = 1
    with pytest.raises(ValueError, match="deterministic"):
        completed(metric)


def test_authored_large_thruster_reach():
    from reference.large_reach import DEST, SCENE, LEVEL, envelope
    from playgrad.files import sha
    data = read(DEST)
    assert data["level"] == LEVEL and data["scene"] == sha(SCENE)
    assert data["source"] == sha("reference/large_reach.py")
    assert data["bounds"] == pytest.approx(envelope(read(SCENE)))
    assert data["bounds"]["max_thrust_acceleration"] < data["bounds"]["gravity"]
    assert data["bounds"]["rise_needed"] > 0
    assert sorted(v["steps"] for v in data["original"].values()) == [20,20,29,29]
    assert all(not v["won"] and v["score"] < 0 for v in data["original"].values())
    assert read("reports/official/results/transfer-large-001/comparison.json")["outcomes"] == {"hazard":22}
    assert all(r["wins_by_id"][LEVEL]["original"] == 0
               for r in read("reports/kinetix_sfl_original.json")["agents"].values())
