from pathlib import Path
from types import SimpleNamespace

import pytest
from playgrad import handoff
from playgrad.files import read, write


def test_dry_run_is_one_bounded_job(tmp_path, monkeypatch):
    root = tmp_path/"staged"
    original = read
    def local_report(path):
        if str(path) == "reports/phase1.json":
            return {"source_sha256": handoff.tree_hash()}
        return original(path)
    monkeypatch.setattr(handoff, "read", local_report)
    handoff.bundle(root)
    args = SimpleNamespace(bundle=root, max_run_seconds=600, max_gpu_seconds=600, check="integration-smoke",
                           backend="modal", gpu="L4", out=tmp_path/"plan.json")
    handoff.plan(args)
    result = read(args.out)
    assert result["dry_run"] and len(result["jobs"]) == 1
    job, = result["jobs"]
    assert job["work_cutoff"] == 540 and job["timeout"] == 590 and job["max_calls"] == 1
    assert all(not Path(p).is_absolute() for p in result["files"])
    args.max_run_seconds = 601
    with pytest.raises(ValueError):
        handoff.plan(args)
    (root/"unknown").touch()
    with pytest.raises(ValueError, match="Unexpected"):
        handoff.validate(root)
    (root/"unknown").unlink()
    write(root/"fixtures/probes.json", {})
    with pytest.raises(ValueError, match="Changed"):
        handoff.validate(root)


def test_isolated_handoff_scores_saved_control(tmp_path,monkeypatch):
    """Do not let the dev container's extra reference files hide packaging mistakes."""
    import os
    import shutil
    import subprocess
    import sys
    root = tmp_path/"bundle"
    monkeypatch.setattr(handoff, "read", lambda path: {"source_sha256": handoff.tree_hash()}
                        if str(path)=="reports/phase1.json" else read(path))
    handoff.bundle(root)
    run = tmp_path/"task"
    shutil.copytree(root/"reports/modal/h4-control-003/task", run)
    subprocess.run([sys.executable,"scripts/closed_eval.py",run,"--backend","mujoco_cpu"], check=True,
                   cwd=root,env=dict(os.environ, PYTHONPATH=str(root)),timeout=90)
    assert read(run/"mujoco_cpu.json") == read("reports/modal/h4-control-003/task/mujoco_cpu.json")


def test_bundle_core_imports_without_local_repository(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    for filename in handoff.FILES:
        if filename.startswith("playgrad/"):
            path=tmp_path/filename
            path.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(filename,path)
    cmd="from playgrad import craft, engine, levels, gpu_task, ppo, shac, train"
    subprocess.run([sys.executable,"-B","-c",cmd],check=True,cwd=tmp_path,
                   env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(tmp_path),
                       str(Path("upstream/NablaPO/src").resolve()),
                       str(Path("upstream/NablaEngine/src").resolve())))),timeout=60)
