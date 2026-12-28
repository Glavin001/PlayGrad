"""Offline fixtures only. No simulator, trainer, scheduler or held-out starts."""

import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from playgrad.files import read, sha, write
from scripts import family_summary as fs


def synthetic_panel(level="wheel", method="ppo"):
    data = read(f"reports/dense/family-{level}-preflight.json")
    data["method"] = method
    data["batches"] = [{"updates": list(range(65))}]
    stages = []
    for i in range(65):
        # Reuse archived physical rows to exercise the format, changing the
        # checkpoint metadata to match the local synthetic receipt only.
        row = copy.deepcopy(data["stages"][min(i // 16, 4)])
        row.update(update=i, decisions=128 * i, snapshot=f"actor_{i:06d}.npz")
        stages.append(row)
    data["stages"] = stages
    data["transitions"] = fs.transitions(stages)
    return data


def synthetic_log(ppo):
    return [
        {
            "update": i if ppo else i - 1,
            "env_steps": 128 * i,
            "wall_s": 1 + i * 0.25,
            "update_s": 0.25,
        }
        for i in range(1, 65)
    ]


def setup_reference(root):
    for level in fs.LEVELS:
        name = f"dense/family-{level}-preflight.json"
        write(root / name, read(Path("reports") / name))
        name = f"modal/native-{level}-001/task/training.json"
        write(root / name, read(Path("reports") / name))


def placeholder_run(root, level, method, seed):
    slug = f"{level}-{method}-{seed}"
    folder = root / "modal" / ("dense-" + slug)
    task = folder / "task"
    job = {"engine": "fixture", "check": "family-dense-" + method}
    write(
        folder / "reservation.json",
        {"plan": {"jobs": [job], "bundle_sha256": "test"}, "reserved_usd": 0.1},
    )
    trained = read(root / f"modal/native-{level}-001/task/training.json")
    trained.update(seed=seed, method=method, train_seconds=32.0, checkpoints=list(range(65)))
    write(task / "training.json", trained)
    data = synthetic_panel(level, method)
    history = []
    (task / "ckpt").mkdir()
    for u, stage in enumerate(data["stages"]):
        item = {"update": u, "env_steps": 128 * u}
        for key in ["actor", "full"]:
            path = task / f"ckpt/{key}_{u:06d}.npz"
            path.write_text(f"fixture {key} {u}")
            item[key] = sha(path)
        stage["snapshot_sha256"] = item["actor"]
        history.append(item)
    if method == "ppo":
        write(task / "metrics.json", synthetic_log(True))
    else:
        (task / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in synthetic_log(False)))
    write(task / "policy_spec.json", {})
    data["policy_spec_sha256"] = sha(task / "policy_spec.json")
    (task / "windows.npz").write_text("fixture")
    write(
        task / "history.json",
        {
            "uninterrupted": True,
            "method": method,
            "updates": 64,
            "rows": history,
            "windows": sha(task / "windows.npz"),
        },
    )
    hashes = {str(p.relative_to(folder)): sha(p) for p in task.rglob("*") if p.is_file()}
    write(
        folder / "receipt.json",
        {
            "status": "completed",
            "hashes": hashes,
            "seconds": 40.0,
            "execution_estimate_usd": 0.015,
        },
    )
    write(root / "dense" / slug / "dense.json", data)
    return task


@pytest.mark.parametrize("level", ["wheel", "arm"])
def test_recompute_panel(level):
    data = synthetic_panel(level)
    history = [{"actor": s["snapshot_sha256"]} for s in data["stages"]]
    args = [level, "ppo", data["reset_sha256"], history]
    fs.validate_panel(data, *args)
    with pytest.raises(ValueError, match="velocity panel"):
        fs.validate_panel(data, level, "ppo", "other", history)
    row = data["stages"][44]["fresh"]["rows"][31]
    row["effort"] = -1
    with pytest.raises(ValueError, match="physical result"):
        fs.validate_panel(data, *args)
    history[21]["actor"] = "other"
    with pytest.raises(ValueError, match="evaluated actor"):
        fs.validate_panel(data, *args)
    data["stages"].pop()
    with pytest.raises(ValueError, match="all 65"):
        fs.validate_panel(data, *args)


def test_crossings_and_canonical():
    data = synthetic_panel()
    stages = data["stages"]
    for s in stages:
        u = s["update"]
        wins = 32 if u in [11, 12] else 26 if u in [10, 16, 32, 48] else 25
        s["canonical"]["event"] = 1
        s["fresh"]["successes"] = wins
        s["all"]["successes"] = wins + 1
    row = fs.describe_curve(stages, fs.clock(synthetic_log(True), True))
    assert row["final"]["canonical"] == 1
    assert row["final"]["wins"] == 25 and row["final"]["all_wins"] == 26
    assert row["first_threshold"] == 10 and row["first_perfect"] == row["peak"]["update"] == 11
    assert row["dense"] == {"first_sustained": 12, "longest": 3}
    assert row["grid"] == {"first_sustained": 48, "longest": 3}
    assert row["points"][12]["log_s"] == 3
    assert fs.clock(synthetic_log(False), False)[-1] == 17
    bad = synthetic_log(False)
    bad[42]["wall_s"] = bad[41]["wall_s"]
    with pytest.raises(ValueError, match="clock"):
        fs.clock(bad, False)


def test_partial_reports(tmp_path):
    setup_reference(tmp_path)
    data = fs.build(tmp_path)
    assert data["seeds"] == [90] and len(data["rows"]) == 6 and not data["variability"]
    assert "0 of 6" in fs.render(data)
    assert not ET.fromstring(fs.chart(data, "arm")).findall("{*}polyline")
    for seeds in [[], [90, 90], [94]]:
        with pytest.raises(ValueError, match="supported"):
            fs.build(tmp_path, seeds)
    folder = tmp_path / "modal/dense-arm-shac-93"
    write(folder / "reservation.json", {})
    data = fs.build(tmp_path)
    assert data["seeds"] == [90, 93] and len(data["rows"]) == 12
    assert data["rows"][-1]["status"] == "pending receipt"


def test_real_receipt_schema_and_partial_seed_aggregation(tmp_path):
    setup_reference(tmp_path)
    placeholder_run(tmp_path, "wheel", "ppo", 90)
    placeholder_run(tmp_path, "wheel", "ppo", 92)
    placeholder_run(tmp_path, "arm", "nablapo", 90)
    task = placeholder_run(tmp_path, "arm", "shac", 93)
    write(
        tmp_path / "modal/billing.json",
        {"as_of": "fixture", "hourly_rows": {"dense-arm-shac-93": [{"cost_usd": 0.02}]}},
    )
    data = fs.build(tmp_path)
    assert data["seeds"] == [90, 92, 93] and len(data["rows"]) == 18
    assert "4 of 18" in fs.render(data)
    assert len(ET.fromstring(fs.chart(data, "wheel")).findall("{*}polyline")) == 4
    assert data["rows"][-1]["decisions_s"] == 256
    assert data["rows"][-1]["posted_usd"] == 0.02 and data["rows"][3]["posted_usd"] is None
    a, b, c = data["variability"]
    assert a["seeds"] == [90, 92] and a["final_sd"] == 0 and a["final_mean"] == 32
    assert b["final_sd"] is c["final_sd"] is None
    panel = tmp_path / "dense/arm-shac-93/dense.json"
    panel.unlink()
    assert fs.build(tmp_path)["rows"][-1]["status"] == "awaiting scores"
    (task / "ckpt/full_000012.npz").write_text("changed")
    assert fs.build(tmp_path)["rows"][-1]["status"] == "invalid"
