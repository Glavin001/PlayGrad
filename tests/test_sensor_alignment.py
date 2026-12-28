"""Archived strip timing and independent checks on the native-renderer pairing."""

import csv

import numpy as np
import pytest
from PIL import Image

from playgrad.files import read, sha
from playgrad.levels import Level
from scripts import sensor_alignment as audit


def test_all_archives_and_visible_role_samples():
    report = read(audit.DEST / "alignment.json")
    assert report["native_sha256"] == sha(audit.DEST / "native.npz")
    with (audit.DEST / "landmarks.csv").open() as f:
        rows = list(csv.DictReader(f))
    levels = audit.catalog()
    assert set(report["levels"]) == set(levels)
    assert len(rows) == report["summary"]["roles"]["expected"]
    errors = [float(r["fraction_diagonal"]) for r in rows if r["fraction_diagonal"]]
    assert len(errors) == report["summary"]["roles"]["both"]
    assert np.percentile(errors, 95) == report["summary"]["roles"]["p95"]
    assert sum(e > 0.01 for e in errors) == report["summary"]["roles"]["outside"]
    absent = [r for r in rows if int(r["native_pixels"]) >= 4 and int(r["ray_pixels"]) < 4]
    assert {(r["level"], r["role"]) for r in absent} == {("l/h6_lorry", "goal")}
    assert len(absent) == report["summary"]["roles"]["visibility_disagreements"] == 9
    with np.load(audit.DEST / "native.npz") as z:
        for name, row in levels.items():
            _, info = audit.source(name, row)
            _, records = audit.poses(name, info)
            np.testing.assert_array_equal(records, z[name + "-poses"])
            assert z[name].shape == (9, 125, 125, 3)
            summary = report["levels"][name]
            assert summary["family"] == sha(
                audit.DEVICE / row["run"] / "levels" / name / "family.json"
            )
            assert summary["tape"]["matching_streams"] == [[0, 1, 2, 3]] + [[]] * 8
            assert all(
                f["step"] in f["best_matching_steps"] and not f["ray_pixel_errors"]
                for f in summary["frames"]
            )


@pytest.mark.parametrize("name", ["l/h6_lorry", "s/h4_thrust_aim"])
def test_replay_checks_the_actual_committed_strip(name):
    folder, info = audit.source(name, audit.catalog()[name])
    ids, records = audit.poses(name, info)
    level = Level(name)
    gpu = np.stack(np.split(np.asarray(Image.open(folder / "mixed.png")), 9, axis=1))
    np.testing.assert_array_equal(audit.replay(level, records, audit.host_cast()), gpu)
    with np.load(audit.DEST / "native.npz") as z:
        one = audit.observations(level, ids, records[0], z[name][0], gpu[0])
    if name == "l/h6_lorry":
        goal = next(r for r in one if r["role"] == "goal")
        assert goal["original"]["pixels"] == 308
        assert goal["port"]["pixels"] == 0 and goal["error"] is None
    info["motion"]["mixed"]["trace"][0]["q"][0] += 1.0
    assert not np.array_equal(audit.poses(name, info)[1], records)


def test_floor_last_preserves_archives_and_recovers_lorry_goal():
    from scripts.render_metrics import PORT

    folder = audit.DEST / "floor-last"
    evidence = read(folder / "comparison.json")
    assert evidence["source"] == sha(audit.DEST / "alignment.json")
    assert evidence["archived_exact"] == 666 and not evidence["gpu_verified"]
    assert evidence["roles"]["visibility_disagreements"] == 0
    assert evidence["roles"]["outside"] == 105
    assert evidence["paired_errors"]["recovered"] == 9
    assert evidence["paired_errors"]["new_outside"] == 0
    assert evidence["paired_errors"]["larger"] == 127
    for run, digest in evidence["archived_engine_py_sha256"].items():
        plan = read(audit.DEVICE / run / "reservation.json")["plan"]
        assert plan["files"]["playgrad/engine.py"] == digest
    name = "l/h6_lorry"
    level = Level(name)
    preserved = level.xml
    with np.load(audit.DEST / "native.npz") as z:
        records = z[name + "-poses"]
    cast = audit.host_cast()
    archived = audit.replay(level, records, cast)
    corrected = audit.replay(level, records, cast, corrected=True)
    assert level.xml == preserved
    changed = (archived != corrected).any(-1)
    np.testing.assert_array_equal(changed.sum((1, 2)), np.full(9, 308))
    assert np.all(archived[changed] == PORT[3])
    assert np.all(corrected[changed] == PORT[2])
