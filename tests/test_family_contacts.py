"""Verify contact diagnostics against independent archived and original runtime results."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from playgrad.files import read, sha, write
from scripts.family_contacts import arrays, compare, contact_metrics, intervals, summary


def test_touching_intervals_are_one_based_and_clipped_to_shared_prefix():
    assert intervals([]) == []
    result = contact_metrics([0, 3, 1, 0, 4], [1, 1, 0, 0])
    assert result["common_counts"] == {
        "engine_only": 1,
        "original_only": 1,
        "both": 1,
        "neither": 1,
    }
    assert result["first_engine_minus_original"] == 1
    assert result["engine_intervals"] == [[2, 3], [5, 5]]
    assert result["common_disagreements"] == [[1, 1], [3, 3]]
    assert contact_metrics([0, 0, 2], [1, 0])["first_engine_minus_original"] is None


def test_post_decision_pose_wrap_and_excluded_tail():
    a = {
        "q": np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 2 * np.pi + 0.2], [99.0, 1.0, 5.0]]),
        "v": np.zeros((3, 3)),
        "actions": np.zeros((2, 6)),
        "contacts": [0, 2],
    }
    b = {"q": np.zeros((2, 3)), "v": np.zeros((2, 3)), "actions": np.zeros((1, 6)), "contacts": [0]}
    r = compare(a, b)
    assert r["common_decisions"] == 1
    assert r["pose"]["angle_rad"]["max"] == pytest.approx(0.2)
    assert r["pose"]["position_l2"]["max"] == 5
    assert r["first_command_difference"] is None
    assert r["max_abs_q_unwrapped"] > 6
    row = {**r, "update": 0, "engine": {"event": "goal"}, "original": {"event": "hazard"}}
    assert summary([row])["different_outcomes"] == [0]
    b["v"][0, 0] = 0.1
    with pytest.raises(AssertionError):
        compare(a, b)


def test_reject_invalid_tape(tmp_path):
    path = tmp_path / "000000.npz"
    np.savez(path, actions=np.zeros((1, 6)), rewards=[0.0], observations=[np.nan])
    with pytest.raises(ValueError, match="changed trajectory"):
        arrays(path, "wrong", 1)
    with pytest.raises(ValueError, match="invalid trajectory"):
        arrays(path, sha(path), 1)


def proxy(tmp):
    """Repackage genuine stock wheel closed-loop arrays only in the test's temporary tree."""
    job = "transfer-wheel-001"
    src = Path("reports/modal") / job / "bench"
    native = Path("reports/official/results") / job
    stock = Path("reports/modal/joint-wheel-001/stock")
    data = read(stock / "result.json")
    curve = read(native / "native-curve.json")
    run = tmp / "modal/proxy"
    out = tmp / "official/results/proxy"
    (run / "bench/ckpt").mkdir(parents=True)
    (run / "feedback").mkdir()
    shutil.copyfile(src / "policy_spec.json", run / "bench/policy_spec.json")
    rows = []
    ids = [0, 24414]
    for u in ids:
        key = f"{u:06d}"
        row = next(r for r in data["checks"] if r["update"] == u)
        tape = stock / (key + ".npz")
        assert row["replay_sha256"] == sha(tape)
        actor = f"ckpt/actor_{key}.npz"
        shutil.copyfile(src / actor, run / "bench" / actor)
        shutil.copytree(native / key, out / key)
        closed = row["closed"]
        dest = run / "feedback" / tape.name
        with np.load(tape) as z:
            np.savez_compressed(dest, **{k[7:]: z[k] for k in z if k.startswith("closed_")})
        rows.append(
            {
                "trace": sha(dest),
                "update": u,
                "actor": row["actor"],
                "steps": closed["steps"],
                "score": closed["accumulated_score"],
                "event": closed["outcome"],
            }
        )
    write(
        out / "native-curve.json",
        {**curve, "rows": [r for r in curve["rows"] if r["update"] in ids]},
    )
    write(
        run / "feedback/result.json",
        {"task": curve["level"], "policy": curve["policy"], "rows": rows},
    )
    write(
        run / "receipt.json",
        {
            "status": "completed",
            "hashes": {str(f.relative_to(run)): sha(f) for f in run.rglob("*") if f.is_file()},
        },
    )
    return data


def test_two_archived_wheel_checkpoints(tmp_path):
    expected = proxy(tmp_path)
    code = """from scripts.family_contacts import audit, Path, write
import sys
root = Path(sys.argv[1])
write(root/"output.json",audit("proxy",root=root))
"""
    subprocess.run(
        [".venv-kinetix/bin/python", "-c", code, str(tmp_path)],
        check=True,
        timeout=150,
        env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src"},
    )
    result = json.loads((tmp_path / "output.json").read_text())
    assert result["summary"]["checkpoints"] == 2
    for row in result["rows"]:
        archived = next(r for r in expected["checks"] if r["update"] == row["update"])["closed"]
        assert row["common_decisions"] == archived["common_steps"]
        assert row["max_abs_q_unwrapped"] == pytest.approx(archived["max_pose_error"])
        assert row["max_abs_v"] == pytest.approx(archived["max_velocity_error"])
    assert result["rows"][0]["contacts"]["common_counts"]["both"] == 256
