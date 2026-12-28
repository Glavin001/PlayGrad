"""No uploader, login, or W&B dependency in these archive tests."""

import hashlib
import json
import math
from pathlib import Path

import pytest

from scripts.wandb_inventory import record, records


@pytest.fixture(scope="module")
def archive():
    return {r["id"]: r for r in records()}


def test_gpu_archive_preserves_checkpoints_and_failures(archive):
    failed = {name for name, r in archive.items() if r["summary"]["failed"]}
    assert {f"h4-control-00{i}" for i in (1, 2, 3)} <= failed
    assert archive["h4-control-001"]["history"] == []
    assert archive["h4-control-004"]["summary"]["score_only"]
    assert "kinetix-check-01" not in archive
    assert "ppo-replay-001" not in archive
    seen = set()
    for name, r in archive.items():
        files = set(r["files"])
        assert len(files) == len(r["files"]) == r["summary"]["file_count"]
        assert files.isdisjoint(seen)
        seen.update(files)
        assert r["summary"]["bytes"] == sum(p.stat().st_size for p in files)
        assert all(
            not p.is_absolute()
            and p.name
            not in {
                "app.json",
                "reservation.json",
                "worker.log",
                "call.json",
                "launcher.json",
                "terminal.json",
            }
            and (
                p.suffix in {".csv", ".npz", ".json", ".jsonl", ".toml"}
                or r["job_type"] == "kinetix-ppo-first"
                and p.name in ("model-0.msgpack", "model-1.msgpack")
                or r["job_type"] in ("kinetix-ppo-prefix", "kinetix-jax2d-prefix")
                and p.name in {f"model-{n}.msgpack" for n in (0, 1, *range(64, 762, 64), 762)}
            )
            for p in files
        )
        assert set((Path("reports/modal") / name).glob("*/ckpt/*.npz")) <= files
        assert all(
            isinstance(x, (str, float, int))
            for x in (*r["config"].values(), *r["summary"].values())
        )
        updates = [row["update"] for row in r["history"]]
        assert updates == sorted(set(updates))
        assert all(math.isfinite(v) for row in r["history"] for v in row.values())
        json.dumps({k: v for k, v in r.items() if k != "files"}, allow_nan=False)


def test_release_training_and_original_scores_use_completed_updates(archive):
    dmc = archive["bench-cheetah-001"]
    assert dmc["group"] == "release" and dmc["job_type"] == "bench-official"
    assert dmc["config"]["learner.num_envs"] == 512
    assert dmc["config"]["learner.actor.hidden"] == "[256,256,256]"
    assert "run.out" not in dmc["config"]
    rows = {r["update"]: r for r in dmc["history"]}
    assert "train/actor_loss" not in rows[0]
    assert rows[1]["env_steps"] == 4096 and "train/actor_loss" in rows[1]
    assert rows[24414]["env_steps"] == 99999744
    assert rows[24414]["native/return"] == pytest.approx(916.4002)
    assert rows[24414]["nominal/return"] == pytest.approx(916.24475)
    assert Path("reports/official/results/bench-cheetah-001/policy/actor.npz") in dmc["files"]
    transfer = archive["transfer-h4-001"]
    assert Path("reports/official/portable/transfer-h4-001/actor.npz") in transfer["files"]
    assert Path("reports/official/drift/transfer-h4-001/drift.json") in transfer["files"]
    native = {r["update"]: r for r in transfer["history"] if "native/score" in r}
    assert len(native) == 22 and native[4880]["native/event"] == -1
    assert native[4880]["nominal/return"] > 1


def test_exploratory_native_curves(archive):
    ppo = archive["dense-ppo-92"]
    assert ppo["group"] == "exploratory"
    assert len(ppo["history"]) == 257
    assert ppo["history"][1]["env_steps"] == 256
    assert "train/policy_loss" in ppo["history"][1]
    assert ppo["history"][0]["native/fresh_successes"] == 8
    for name, count in [
        ("critic-replay-001", 257),
        ("dense-arm-shac-93", 65),
        ("native-shac-001", 9),
    ]:
        assert sum("native/fresh_successes" in r for r in archive[name]["history"]) == count
    assert "control/nominal/return" in next(
        r for r in archive["h4-control-003"]["history"] if r["update"] == 32
    )


def test_future_retrieval_requires_no_evaluator_or_external_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = Path("runs/modal-ledger/future-bench-001")
    (folder / "bench/ckpt").mkdir(parents=True)
    plan = {
        "jobs": [
            {"check": "bench-official", "gpu": "L4", "engine": "control", "task": "cheetah-run"}
        ]
    }
    (folder / "reservation.json").write_text(json.dumps({"plan": plan}))
    assert record(folder) is None
    receipt = {"status": "completed", "hashes": {}}
    for name in (
        "worker.log",
        "call.json",
        "app.json",
        "bench/source.py",
        "bench/ckpt/foreign.npz",
    ):
        (folder / name).write_text("private")
        receipt["hashes"][name] = hashlib.sha256(b"private").hexdigest()
    dump = folder / "receipt.json"
    dump.write_text(json.dumps(receipt))
    item = record(folder)
    assert item["files"] == [dump] and item["history"] == []
    ckpt = folder / "bench/ckpt/actor_000000.npz"
    ckpt.symlink_to("foreign.npz")
    receipt["hashes"]["bench/ckpt/actor_000000.npz"] = "bad"
    dump.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Unsafe archive"):
        record(folder)
    ckpt.unlink()
    ckpt.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Unverified device"):
        record(folder)
    del receipt["hashes"]["bench/ckpt/actor_000000.npz"]
    raw = b'{"endpoint":"https://example.invalid"}'
    (folder / "evaluation.json").write_bytes(raw)
    receipt["hashes"]["evaluation.json"] = hashlib.sha256(raw).hexdigest()
    dump.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="sensitive"):
        record(folder)


def test_native_first_ppo_gpu_receipt_and_score(tmp_path, monkeypatch):
    import numpy as np

    from playgrad.files import sha, write

    monkeypatch.chdir(tmp_path)
    folder = Path("runs/modal-ledger/kinetix-ppo-test")
    level = "l/h4_cartpole"
    job = {"check": "kinetix-ppo-first", "task": level, "engine": "control", "gpu": "L4"}
    write(folder / "reservation.json", {"plan": {"jobs": [job]}})
    write(folder / "effective.json", {"num_minibatches": 32, "update_epochs": 8, "gamma": 0.995})
    write(folder / "state_schema.json", [".test"])
    points = []
    for i in (0, 1):
        state = folder / f"state-{i}.npz"
        model = folder / f"model-{i}.msgpack"
        model.write_bytes(b"binary fixture")
        np.savez(state, np.array([i]))
        points.append(
            {
                "update": i,
                "params_sha256": sha(model),
                "state_sha256": sha(state),
                "bitwise_roundtrip": True,
                "decisions": i * 131072,
                "optimizer_steps": i * 256,
            }
        )
    data = {
        "jax": "0.12.0.1",
        "level": level,
        "platform": "gpu",
        "profile": "matched",
        "source": "nablaengine",
        "num_steps": 64,
        "num_train_envs": 2048,
        "schedule_updates": 81920,
        "rng_verified": True,
        "schema_sha256": sha(folder / "state_schema.json"),
        "completed_episode_means": {"GoalR": 0.2},
        "step_seconds": 1.3,
    }
    write(folder / "initial.json", {**data, "checkpoints": points[:1]})
    write(folder / "compile.json", {**data, "checkpoints": points[:1]})
    write(folder / "update.json", {**data, "checkpoints": points})
    write(
        folder / "evaluation.json",
        {
            "task": level,
            "check": job["check"],
            "effective_sha256": sha(folder / "effective.json"),
            "update_sha256": sha(folder / "update.json"),
        },
    )
    for extra in ("model-2.msgpack", "state-2.npz", "worker.log", "helper.py"):
        (folder / extra).write_bytes(b"ignored")
    hashes = {p.name: sha(p) for p in folder.iterdir() if p.name != "reservation.json"}
    write(folder / "receipt.json", {"status": "completed", "hashes": hashes})
    result = record(folder)
    assert result["summary"]["actors"] == result["summary"]["full_checkpoints"] == 2
    assert len(result["files"]) == 11
    assert result["history"][1]["train/GoalR"] == 0.2
    assert result["history"][1]["timing/step_seconds"] == 1.3
    assert result["config"]["gamma"] == 0.995
    native = Path("reports/official/results") / folder.name / "original.json"
    evaluation = {
        "update_sha256": hashes["update.json"],
        "source": "nablaengine",
        "profile": "matched",
        "level": level,
        "attempts": 20,
        "evaluation_seed": 1,
        "checkpoints": [
            {
                "update": p["update"],
                "sha256": p["params_sha256"],
                "decisions": p["decisions"],
                "wins": p["update"],
            }
            for p in points
        ],
    }
    write(native, evaluation)
    assert record(folder)["history"][1]["native/wins"] == 1
    evaluation["checkpoints"][1]["sha256"] = "forged"
    write(native, evaluation)
    with pytest.raises(ValueError, match="evaluation checkpoint mismatch"):
        record(folder)
    native.unlink()
    (folder / "state-1.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Unverified device"):
        record(folder)
    # Failed jobs can still recover real pre-update state files.
    write(
        folder / "receipt.json",
        {
            "status": "timed_out",
            "hashes": {
                k: v
                for k, v in hashes.items()
                if k in ("initial.json", "state_schema.json", "model-0.msgpack", "state-0.npz")
            },
        },
    )
    early = record(folder)
    assert early["summary"]["failed"] and [r["update"] for r in early["history"]] == [0]
    job["check"] = "native-ppo"
    write(folder / "reservation.json", {"plan": {"jobs": [job]}})
    assert record(folder)["files"] == [folder / "receipt.json"]
