"""Offline only. Never submit, initialize CUDA or touch the production ledger."""

import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from nablaengine import jax_ffi

from playgrad import handoff
from playgrad.__main__ import main
from playgrad.engine import Engine, pair_products
from playgrad.files import read, sha, write
from playgrad.levels import Level
from scripts import families_gpu, gpu_worker, modal_run
from scripts.families_pack import build

LEVEL = "m/arm_left"


def tape_plan(*names):
    catalog = read("reports/families.json")["levels"]
    return {
        "files": {
            f"runs/families/{n}/manifest.json": catalog[n]["manifest_sha256"]
            for n in names
        },
        "jobs": [{"check": "family-tape", "levels": list(names)}],
    }


def test_reservation_requires_missing_tape_and_verified_original(tmp_path):
    levels = list(modal_run.TAPE_SOURCES)
    first, second = tape_plan(*levels[:2]), tape_plan(*levels[2:])
    with pytest.raises(RuntimeError, match="Missing original"):
        modal_run.reserve(tmp_path, "missing", first, 30)
    for source in set(modal_run.TAPE_SOURCES.values()):
        shutil.copytree(Path("reports/modal") / source, tmp_path / source)
    for group in ([], [LEVEL, LEVEL], levels[:5], ["s/h2_one_wheel_car"]):
        with pytest.raises(ValueError, match="early models"):
            modal_run.validate_tape_levels(group)
        with pytest.raises(ValueError, match="early models"):
            handoff.manifest(group, family_tape=True)
    with pytest.raises(ValueError, match="isolated"):
        handoff.manifest([LEVEL], family_tape=True, family_training=True)
    with pytest.raises(ValueError, match="30"):
        modal_run.reserve(tmp_path, "over", first, 30.01)
    with pytest.raises(RuntimeError, match="exhausted"):
        modal_run.reserve(tmp_path, "over", first, 2)
    changed = tape_plan(LEVEL)
    changed["files"][f"runs/families/{LEVEL}/manifest.json"] = "other"
    with pytest.raises(RuntimeError, match="Unverified"):
        modal_run.reserve(tmp_path, "wrong", changed, 30)
    run = modal_run.reserve(tmp_path, "first", first, 30)
    with pytest.raises(RuntimeError, match="Duplicate"):
        modal_run.reserve(tmp_path, "overlap", tape_plan(LEVEL), 30)
    other = modal_run.reserve(tmp_path, "second", second, 30)
    assert read(other / "reservation.json")["concurrent"] == 2
    write(run / "receipt.json", {"status": "completed"})
    with pytest.raises(RuntimeError, match="Duplicate"):
        modal_run.reserve(tmp_path, "again", first, 30)
    # Also block recordings in a failed run, even if only a hash survives.
    path = f"levels/{levels[-1]}/decisions.npz"
    write(other / "receipt.json", {"status": "failed", "hashes": {path: "recorded"}})
    with pytest.raises(RuntimeError, match="Duplicate"):
        modal_run.reserve(tmp_path, "partial", second, 30)
    write(other / "receipt.json", {"status": "failed"})
    (other / path).parent.mkdir(parents=True)
    (other / path).touch()
    with pytest.raises(RuntimeError, match="Duplicate"):
        modal_run.reserve(tmp_path, "partial", second, 30)


def test_cli_bundle_and_capture_worker(tmp_path, monkeypatch):
    # Generate the real CPU package from pinned data, independent of runs/ caches.
    build(tmp_path / "runs/families", tmp_path / "catalog.json", LEVEL)
    original = Path.cwd()
    for parent in (
        "playgrad",
        "scripts",
        "reports",
        "fixtures",
        "notices",
        "configs",
        "locks",
    ):
        (tmp_path / parent).symlink_to(original / parent, target_is_directory=True)
    for f in handoff.FILES:
        if "/" not in f:
            shutil.copyfile(f, tmp_path / f)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(handoff, "revision", lambda: "test")
    monkeypatch.setattr(
        handoff, "tree_hash", lambda: read("reports/phase1.json")["source_sha256"]
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["gamebench", "bundle", "--out", "bundle", "--family-tape", "--levels", LEVEL],
    )
    main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gamebench",
            "plan",
            "--engine",
            "candidate",
            "--bundle",
            "bundle",
            "--out",
            "plan.json",
            "--check",
            "family-tape",
            "--dry-run",
        ],
    )
    main()
    plan = read("plan.json")
    root = Path("bundle")
    job = modal_run.verify(root, plan)
    assert job["levels"] == [LEVEL] and job["check"] == "family-tape"
    assert plan["family_tape"] and plan["files"]["playgrad/device_trace.py"] == sha(
        "playgrad/device_trace.py"
    )
    with pytest.raises(ValueError, match="Tape bundle mismatch"):
        modal_run.verify(root, {**plan, "jobs": [{**job, "check": "family-probe"}]})
    with pytest.raises(ValueError, match="family-tape"):
        handoff.plan(
            SimpleNamespace(
                bundle=root,
                check="family-probe",
                max_run_seconds=600,
                max_gpu_seconds=600,
                engine="candidate",
            )
        )

    # Use real commands, Engine.trace_step, masking, packing and diagnostics.
    # Only replace the CUDA integration boundary with a static CPU fixture.
    monkeypatch.chdir(root)
    monkeypatch.setenv("PLAYGRAD_DEADLINE", str(time.monotonic() + 540))
    monkeypatch.setattr(families_gpu, "require_cuda", lambda: None)
    monkeypatch.setattr(jax_ffi, "read_diagnostics", lambda reset: {"calls": 1})

    def forbidden(*args, **kwargs):
        pytest.fail("Trace capture should not run probes, gradients or rendering")

    for function in ("motion", "sensitivity", "Camera"):
        monkeypatch.setattr(families_gpu, function, forbidden)

    def fake_init(self, model, scene, reset):
        self.model, self.scene, self.initial = model, scene, reset
        self.level = Level(LEVEL, scene=scene)
        self.products = pair_products(model, scene)
        self.info = {
            "arch": "sm_89",
            "built": False,
            "engine": "test",
            "key": "test",
            "maxcon": 1,
            "nefc": 0,
            "version": "test",
            "com_words": 0,
        }
        self.decode = lambda value: value

        def identity(q, v, warm, *args):
            empty = jnp.full((len(q), 1), -1, dtype=jnp.int32)
            return q, v, warm, {"pair": empty, "dist": jnp.ones_like(empty)}

        self.integrate = identity

    def invoke(args, check, timeout):
        assert check and timeout == 100 and args[-1] == "--tape-only"
        monkeypatch.setattr(sys, "argv", list(map(str, args[1:])))
        families_gpu.main()

    monkeypatch.setattr(Engine, "__init__", fake_init)
    monkeypatch.setattr(gpu_worker, "subprocess", SimpleNamespace(run=invoke))
    out = tmp_path / "result"
    gpu_worker.family_job(out, "family-tape")
    result = read(out / "evaluation.json")["levels"][LEVEL]
    tape = out / "levels" / LEVEL / "decisions.npz"
    assert result["trace_sha256"] == sha(tape)
    assert (
        result["native_replay"]["substeps"] == 2 * result["native_replay"]["decisions"]
    )
    assert not list(out.rglob("*.png"))
    with np.load(tape, allow_pickle=False) as recorded:
        assert str(recorded["name"]) == LEVEL
        assert recorded["poses"].shape[:2] == (result["native_replay"]["decisions"], 2)
        assert set(recorded["stream"]) == {0, 1, 2, 3}
        assert recorded["previous_known"].all()
