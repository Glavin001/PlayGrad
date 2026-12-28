from pathlib import Path
import pytest
from playgrad.files import read, write
from playgrad.journal import fetch, matching
from scripts.phase2 import main


def test_offline_fetch_and_verify(tmp_path):
    owner = Path("reports/modal")
    name = "family-arm-001"
    plan = read(owner/name/"reservation.json")["plan"]
    write(tmp_path/"plan.json", plan)
    dest = tmp_path/"copy"
    job, status = fetch(tmp_path/"plan.json", dest, ledger=owner)
    assert job == dest/name and status == "completed"
    assert main(dest, tmp_path/"journal")
    row = read(tmp_path/"journal.json")["runs"][name]
    assert row["resets"]["identical_float32"]
    assert read(tmp_path/"journal.json")["totals"]["reserved_usd"] == row["reservation"]
    write(dest/"billing.json", dict(as_of="test", hourly_rows={name:[dict(cost_usd="0.01")]}))
    assert main(dest, tmp_path/"settled")
    totals = read(tmp_path/"settled.json")["totals"]
    assert totals["reserved_usd"] == 0 and totals["posted_usd"] == .01
    assert row["native"]["trained"]["successes"] == 33
    assert "Control recovery" not in (tmp_path/"journal.md").read_text()
    assert fetch(tmp_path/"plan.json", dest, ledger=owner)[0] == job
    (job/"task/training.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        fetch(tmp_path/"plan.json", dest, ledger=owner)


def test_ambiguous_and_pending(tmp_path):
    for name in ("one","two"):
        write(tmp_path/name/"reservation.json", {"plan":{}})
    with pytest.raises(ValueError,match="2 matching"):
        matching({}, tmp_path)
    assert matching({}, tmp_path, "two") == tmp_path/"two"
    assert not main(tmp_path, tmp_path/"summary")
    assert set(read(tmp_path/"summary.json")["unresolved"]) == {"one", "two"}
