import copy
from pathlib import Path

import pytest

from playgrad.files import write
from scripts.bench_plan import package
from scripts.bench_worker import checked_command
from scripts.modal_run import reserve, verify, verified_inputs
from scripts.official_nabla import ROOT, TASKS


@pytest.mark.parametrize("task", TASKS)
def test_official_offline_dispatch(tmp_path, monkeypatch, task):
    key = "a"*20
    lib = tmp_path/f"libdk_g1_sm_89_{key}.so"
    lib.write_bytes(b"\x7fELF\x02\x01"+bytes(12)+b"\x3e\x00")
    write(tmp_path/(task+".json"), dict(name=task, library=lib.name, key=key))
    plan = package(task, tmp_path, tmp_path)
    bundle = tmp_path/"bundle"
    job = verify(bundle, plan)
    assert verified_inputs(bundle, tmp_path, job) == [lib]
    for key, val in (("engine","candidate"),("seed",90),("task","custom"),("updates",32),("timeout",601)):
        changed = copy.deepcopy(plan)
        changed["jobs"][0][key] = val
        with pytest.raises(ValueError):
            verify(bundle, changed)
    run = reserve(tmp_path, "official-first", plan, 30)
    write(run/"receipt.json", dict(status="completed"))
    with pytest.raises(RuntimeError, match="Duplicate"):
        reserve(tmp_path, "official-duplicate", plan, 30)
    lib.write_bytes(lib.read_bytes()+b"!")
    with pytest.raises(ValueError):
        verified_inputs(bundle, tmp_path, job)
    monkeypatch.chdir(bundle)
    args = checked_command(ROOT, tmp_path)
    assert args[1:3] == ["-m","nablapo.cli.train"]
    assert args[6:] == ([] if task == "cheetah-run" else ["--set", f"task.env={task}"])
    recipe = Path("recipe.toml")
    recipe.write_text(recipe.read_text().replace("updates = 24414","updates = 32"))
    with pytest.raises(ValueError):
        checked_command(ROOT, tmp_path)


def test_only_distinct_official_tasks_can_overlap(tmp_path):
    def plan(task):
        return dict(jobs=[dict(check="bench-official", task=task)])
    reserve(tmp_path, "first-task", plan(TASKS[0]), 30)
    reserve(tmp_path, "second-task", plan(TASKS[1]), 30)
    with pytest.raises(RuntimeError, match="Duplicate"):
        reserve(tmp_path, "repeat-task", plan(TASKS[0]), 30)
    with pytest.raises(RuntimeError, match="Unresolved"):
        reserve(tmp_path, "other-check", dict(jobs=[dict(check="dense-shac")]), 30)


def test_boundary_control_matches_existing_treatment_and_rejects_repeats(tmp_path, monkeypatch):
    from playgrad.files import read
    from scripts.modal_run import check_boundary_control
    import shutil

    source = Path("reports/modal")
    task = "s/h4_thrust_aim"
    disk = read(source/"transfer-h4-disk-001/reservation.json")["plan"]
    for name in ("transfer-h4-001", "transfer-h4-disk-001"):
        for key in ("reservation.json", "receipt.json", "bench/config.json"):
            dst = tmp_path/name/key
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source/name/key, dst)
    trial = copy.deepcopy(disk)
    trial["official"] = read(source/"transfer-h4-001/reservation.json")["plan"]["official"]
    trial["official"]["gpu"] = "L40S"
    trial["jobs"][0]["check"] = "boundary-control"
    check_boundary_control(tmp_path, trial)
    for key in ("recipe.toml", "playgrad/transfer.py"):
        bad = copy.deepcopy(trial)
        bad["files"][key] = "invalid"
        with pytest.raises(ValueError, match="source drift"):
            check_boundary_control(tmp_path, bad)
    bad = copy.deepcopy(trial)
    bad["official"]["sha256"] = "invalid"
    with pytest.raises(ValueError, match="stock library"):
        check_boundary_control(tmp_path, bad)
    with pytest.raises(ValueError, match="L40S stock"):
        package(task, tmp_path, transfer=True, matched_control=True, gpu="L4")
    reserve(tmp_path, "matched-first", trial, 30)
    with pytest.raises(RuntimeError, match="Duplicate"):
        reserve(tmp_path, "matched-second", trial, 30)
