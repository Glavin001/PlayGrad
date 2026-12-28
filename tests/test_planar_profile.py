"""Offline guards for attribution of one matched physical window."""
from pathlib import Path

import pytest

from playgrad.files import sha, read
from scripts.modal_run import check_joint_source
from scripts.planar_profile import capture, device_events


def test_only_device_timeline_is_retained():
    gpu = {"ph": "M", "pid": 1, "name": "process_name", "args": {"name": "/device:GPU:0"}}
    host = dict(gpu, pid=2, args={"name": "/host:CPU"})
    event = {"ph": "X", "pid": 1, "tid": 2, "dur": 3}
    assert device_events([host, gpu, {}, dict(event, pid=2), event]) == [gpu, event]


def test_cpu_capture(tmp_path):
    import jax

    fn = jax.jit(lambda x: x + 1).lower(1).compile()
    record = capture(fn, (1,), fn(1), tmp_path)
    assert record["same_output"]
    assert record["device_records"] == 0
    assert record["trace"] == sha(tmp_path / "device.json.gz")
    with pytest.raises(AssertionError):
        capture(fn, (1,), fn(2), tmp_path)


def test_profile_rejects_changed_solver():
    ledger = Path("reports/modal")
    parent = ledger / "static-wheel-001"
    plan = read(parent / "reservation.json")["plan"]
    plan["jobs"][0]["check"] = "joint-profile"
    plan["official"].update(
        check="joint-profile",
        profile_parent=parent.name,
        profile_receipt=sha(parent / "receipt.json"),
    )
    check_joint_source(ledger, plan)
    for block, key in (("official", "profile_receipt"), ("files", "playgrad/planar_static.py")):
        old = plan[block][key]
        plan[block][key] = "changed"
        with pytest.raises(ValueError, match="Changed profile source"):
            check_joint_source(ledger, plan)
        plan[block][key] = old


def test_overlapping_streams_count_once():
    from scripts.planar_timeline import intervals

    assert intervals([{"ts": 5, "dur": 1}, {"ts": 8, "dur": 2},
                      {"ts": 1, "dur": 4.5}, {"ts": 2, "dur": 1}]) == 7


def test_matched_recorded_profile():
    from scripts.joint_report import audit
    from scripts.planar_timeline import JOB, report

    folder = Path("reports/modal") / JOB
    archive = Path("reports/official/jointed-rules") / JOB
    actual = audit(folder)
    assert actual == read(archive / "audit.json")
    assert actual["profile"]["same_gradients"]
    for series in actual["profile"]["traces"].values():
        assert not series["different_lengths"] and not series["different_outcomes"]
        assert len(series["rows"]) == 22
        assert all(not row[key] for row in series["rows"]
                   for key in ("q", "v", "rewards", "final_score_delta"))
    # The second host's NumPy inference differs slightly on raw commands.
    traces = actual["profile"]["traces"]
    assert max(r["actions"] for r in traces["open"]["rows"]) == 0
    assert max(r["actions"] for r in traces["closed"]["rows"]) == 1.1920928955078125e-6
    summary = report(folder / "coupled")
    assert summary == read(archive / "timeline.json")
    groups = summary["groups"]
    assert [groups[k]["width"] for k in ("forward", "record", "reverse")] == [34, 201, 65]
    assert groups["record"]["dynamic_updates"] == 24480
    assert 0 < summary["window"]["busy_ms"] <= summary["window"]["span_ms"]
    assert groups["ffi"]["launches"] == 192
