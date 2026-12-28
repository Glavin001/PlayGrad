"""Exercise frozen-worker input selection and provenance without a GPU or real receipts."""

import pytest

from playgrad.files import sha, write
from scripts.frozen_plan import source_files
from scripts.frozen_worker import cadence, verify_preflight

TASK = "l/mjc_walker"


def actor_name(update):
    return f"actor_{update:06d}.npz"


def test_partial_cadence_only():
    prefix = list(range(0, 24414, 1220))
    assert cadence(map(actor_name, prefix)) == prefix
    for invalid in ([0], [1220, 2440], [0, 2440], [0, 1220, 1220], [*prefix, 24414]):
        with pytest.raises(ValueError, match="contiguous"):
            cadence(map(actor_name, invalid))


def test_source_uses_every_saved_ema_and_never_stages_training_state(tmp_path):
    root = tmp_path / "transfer-walker-001"
    bench = root / "bench"
    ckpt = bench / "ckpt"
    ckpt.mkdir(parents=True)
    for u in (0, 1220, 2440):
        (ckpt / actor_name(u)).write_bytes(str(u).encode())
    (ckpt / "full_002000.npz").write_bytes(b"optimizer")
    write(bench / "policy_spec.json", {"task": {"env": TASK}})
    write(bench / "eval_bench_nominal.json", {})
    write(bench / "original.json", {"should_not_be_read": True})
    receipt = {
        "hashes": {str(f.relative_to(root)): sha(f) for f in bench.rglob("*") if f.is_file()},
        "status": "timed_out",
        "protocol_violation": False,
    }
    write(root / "receipt.json", receipt)
    files, updates = source_files(root, TASK)
    assert updates == [0, 1220, 2440]
    assert set(files) == {
        "actors/policy_spec.json",
        "actors/eval_bench_nominal.json",
        *("actors/ckpt/" + actor_name(u) for u in updates),
    }
    (ckpt / actor_name(3660)).write_bytes(b"extra")
    with pytest.raises(ValueError, match="sequence"):
        source_files(root, TASK)
    (ckpt / actor_name(3660)).unlink()
    (ckpt / actor_name(2440)).write_bytes(b"altered")
    with pytest.raises(ValueError, match="changed actor"):
        source_files(root, TASK)
    write(root / "receipt.json", {**receipt, "status": "completed"})
    with pytest.raises(ValueError, match="timed-out"):
        source_files(root, TASK)


def test_worker_requires_a_matching_successful_preflight(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = {"source": "transfer-walker-001", "updates": [0, 1220]}
    selection = {"last_saved": 1220, "peak": 1220, "final": None}
    write("official.json", spec)
    preflight = {
        **spec,
        "inputs": {"official.json": sha("official.json")},
        "status": "completed",
        "returncode": 0,
        "finite": True,
        "selection": selection,
    }
    write("preflight.json", preflight)
    write(
        "bundle.json", {"files": {**preflight["inputs"], "preflight.json": sha("preflight.json")}}
    )
    assert verify_preflight(spec) == selection
    write("official.json", {**spec, "updates": [0]})
    with pytest.raises(ValueError, match="preflight mismatch"):
        verify_preflight(spec)
    write("official.json", spec)
    write("preflight.json", {**preflight, "status": "failed"})
    with pytest.raises(ValueError, match="preflight mismatch"):
        verify_preflight(spec)
