from pathlib import Path

import pytest
from playgrad.files import read
from playgrad.qualification import build_plan


def test_diagnostic_inventory(tmp_path):
    limits = Path("configs/budgets/qualification.toml")
    plan = build_plan(limits,tmp_path/"plan.json")
    assert "jobs" not in plan and plan["dry_run"]
    assert plan["totals"]["player_local"] == 16
    models = [job for job in plan["cases"] if job["runs_on"] == "modal"]
    levels = [name for job in models for name in job["levels"]]
    assert sorted(levels) == sorted(read("locks/inventory.json")["kinetix"])
    assert all(1 <= len(job["levels"]) <= 4 for job in models)
    assert all(job["limits"]["max_run_seconds"] == 600 for job in models)
    assert sum(job["unique_libraries"] for job in models) <= 68
    for key,value in [("max_models", 5), ("max_run_seconds", 601), ("retries", 1)]:
        bad = tmp_path/"wrong.toml"
        bad.write_text("\n".join(f"{key} = {value}" if line.startswith(key+" ") else line
                                 for line in limits.read_text().splitlines()))
        with pytest.raises(ValueError):
            build_plan(bad,tmp_path/"wrong.json")
