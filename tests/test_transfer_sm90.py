"""Exercise architecture, budget, and original learner controls without a GPU."""

from pathlib import Path

import pytest

from playgrad.files import read, sha, write
from playgrad.transfer import resolved_transfer
from scripts.bench_plan import package
from scripts.bench_worker import build_arch, checked_command
from scripts.modal_run import SM90_TASKS, verified_inputs, verify
from scripts.official_nabla import ROOT


def metadata(folder, task):
    key = "3" * 20
    library = folder / f"libdk_g1_sm_90_{key}.so"
    library.write_bytes(b"\x7fELF\x02\x01" + bytes(12) + b"\x3e\x00")
    info = {
        "key": key,
        "name": task,
        "library": library.name,
        "version": "1.0.5",
        "arch": "sm_90",
        "sha256": sha(library),
        "scene": sha(Path("upstream/Kinetix/kinetix/levels") / (task + ".json")),
        "arch_flags": {"forward": ["-arch=sm_90"], "adjoint": ["-arch=sm_90"]},
    }
    write(folder / (task + ".json"), info)
    return library


@pytest.mark.parametrize("task", SM90_TASKS)
def test_sm90_plan_is_single_unchanged_transfer(task, tmp_path, monkeypatch):
    library = metadata(tmp_path, task)
    plan = package(task, tmp_path, tmp_path, transfer=True, gpu="H100")
    bundle = tmp_path / "bundle"
    job = verify(bundle, plan)
    assert verified_inputs(bundle, tmp_path, job) == [library]
    assert job["projected_usd"] == pytest.approx(0.767952)
    assert job["reservation_usd"] == 1
    assert (job["gpu"], job["max_calls"], job["retries"], job["work_cutoff"]) == ("H100", 1, 0, 540)
    assert plan["official"]["arch"] == "sm_90"
    assert plan["official"]["frozen_feedback"]
    assert not any("ckpt" in p for p in plan["files"])
    assert plan["files"]["scripts/gpu_worker.py"] == sha("scripts/family_feedback.py")
    original, _ = resolved_transfer(task)
    assert original.config.run.updates == 24414 and original.config.run.seed == 0
    with pytest.raises(ValueError, match="Unexpected cache entry"):
        verified_inputs(bundle, tmp_path, {**job, "gpu": "L40S"})
    monkeypatch.setenv("PLAYGRAD_CHECK", "bench-transfer")
    monkeypatch.chdir(bundle)
    command = checked_command(ROOT, tmp_path)
    assert command[1:] == ["-m", "scripts.transfer_run", task, str(tmp_path / "bench")]


def test_scope_and_cross_arch_rejection(tmp_path):
    with pytest.raises(ValueError, match="supported full stock"):
        package("l/mjc_hopper", tmp_path, tmp_path, transfer=True, gpu="H100")
    with pytest.raises(ValueError, match="supported full stock"):
        package("walker-walk", tmp_path, tmp_path, gpu="H100")
    task = SM90_TASKS[0]
    metadata(tmp_path, task)
    with pytest.raises(ValueError, match="Wrong offline build"):
        package(task, tmp_path, tmp_path, transfer=True, gpu="L40S")
    marker = tmp_path / (task + ".json")
    data = read(marker)
    data["arch_flags"]["adjoint"] = ["-arch=sm_89"]
    write(marker, data)
    with pytest.raises(ValueError, match="does not match compiler"):
        package(task, tmp_path, tmp_path, transfer=True, gpu="H100")
    data["arch"] = "sm_89"
    write(marker, data)
    with pytest.raises(ValueError, match="Wrong offline build"):
        package(task, tmp_path, tmp_path, transfer=True, gpu="H100")


def test_sm90_runtime_device_check(monkeypatch):
    from nablaengine import cuda, jax_ffi

    spec = {"gpu": "H100", "arch": "sm_90"}
    monkeypatch.setenv("DK_ARCH", "sm_90")
    monkeypatch.setattr(cuda, "device_arch", lambda: "sm_90")
    assert build_arch(spec) == "sm_90"
    monkeypatch.setattr(cuda, "device_arch", lambda: None)
    monkeypatch.setattr(jax_ffi, "_device_arch", lambda: "sm_90", raising=False)
    assert build_arch(spec) == "sm_90"
    monkeypatch.setattr(cuda, "device_arch", lambda: "sm_89")
    with pytest.raises(ValueError, match="Hopper"):
        build_arch(spec)
    monkeypatch.setattr(cuda, "device_arch", lambda: "sm_90")
    monkeypatch.setenv("DK_ARCH", "sm_89")
    with pytest.raises(ValueError, match="Hopper"):
        build_arch(spec)
    assert build_arch({"gpu": "L40S"}) == "sm_89"
