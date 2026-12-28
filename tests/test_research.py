import pytest

from playgrad.files import write
from playgrad.research import BUDGET, plan, registration, verify_plan


def test_research_registration(tmp_path):
    path = tmp_path/"proposal.json"
    data = plan(path)
    assert data == registration()
    assert not data["eligible"]
    assert len(set(data["evaluation"])) == 90
    assert len(data["visual_training"]["withheld"]) == 13
    assert not set(data["visual_training"]["withheld"]) & set(data["settings"]["withheld"])
    assert len([cell for cell in data["cells"] if "H6" in cell["hypotheses"]]) == 20
    for cell in data["cells"]:
        cap = cell["limits"]
        assert cap["work_seconds"] < cap["max_run_seconds"] <= 600
        assert cap["retries"] == 0 and not cap["resume"]
    with pytest.raises(ValueError,match="Incomplete task qualification"):
        verify_plan(path)
    data["eligible"] = True
    write(path,data)
    with pytest.raises(ValueError,match="changed"):
        verify_plan(path)


def test_cap(tmp_path):
    limits = tmp_path/"limits.toml"
    limits.write_text(BUDGET.read_text().replace("600","601"))
    with pytest.raises(ValueError,match="unsafe"):
        registration(limits=limits)
