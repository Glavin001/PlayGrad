"""Source starts, modified graph and measured labels remain independently inspectable."""

from types import SimpleNamespace

import numpy as np
import pytest

from playgrad.files import read, sha
from playgrad.physics import load
from playgrad.procedural import authored
from scripts import kinetix_matrix as matrix
from scripts.planar_supplement import BASE, PROBE, Placement, adjust, missing, sources


def test_only_missing_strata_and_preserved_thresholds():
    baseline = read(BASE)
    data = read(PROBE / "summary.json")
    labels = missing()
    assert data["baseline"] == sha(BASE)
    assert data["thresholds"] == baseline["thresholds"] == matrix.LIMITS
    assert data["sources"] == sources()
    assert data["schedule"] == sha("scripts/kinetix_matrix_cases.py")
    assert {k: r["target"] for k, r in data["levels"].items()} == labels
    assert baseline["summary"]["both_measured"] == 33
    assert list(labels.values()).count("smooth") == 24
    assert list(labels.values()).count("contact") == 17
    summary = matrix.summarize(data["levels"])
    assert all(data["summary"][k] == v for k, v in summary.items())
    assert summary["paired_traces"] == 41 * 32
    assert data["summary"]["target_measured"] == data["summary"]["target_pass"] == 41
    assert summary["measured_pass"] == summary["timeout"] == summary["terminal"] == 41
    assert summary["restore_checks"] == 41 * matrix.SHORT
    assert data["summary"]["fixed_pins"] == ["l/gears", "l/h15_swing_up", "m/arm_up"]


def test_source_slots_and_anchors_round_trip(tmp_path):
    for name, row in read(PROBE / "summary.json")["levels"].items():
        scene = load(name)
        before = Placement(scene)
        moved = set()
        for move in row["moves"]:
            ids = move["ids"]
            assert tuple(ids) == before.group[ids[0]]
            assert set(move["fixed"]) == set(ids) - before.dynamic
            assert not moved.intersection(ids) and min(ids) >= 4
            moved.update(ids)
            if move["fixed"] or row["target"] == "smooth":
                assert move["dv"] == [0.0, 0.0]
            else:
                assert np.isclose(np.linalg.norm(move["dv"]), 0.25)
        restored = adjust(scene, row["moves"])
        authored.save(tmp_path / "scene.json", restored)
        assert sha(tmp_path / "scene.json") == row["scene_sha256"]
        after = Placement(restored)
        with np.load(PROBE / "native" / (name + ".npz"), allow_pickle=False) as raw:
            pose = np.column_stack(
                (
                    after.pose,
                    [b["velocity"] for b in after.bodies],
                    [b["angular_velocity"] for b in after.bodies],
                )
            )
            np.testing.assert_array_equal(raw["initial"], pose.astype(np.float32))


def test_raw_evidence_recomputes_every_target():
    for name, row in read(PROBE / "summary.json")["levels"].items():
        files = {k: PROBE / k / (name + ".npz") for k in ("native", "cpu")}
        assert row["raw"] == {k: sha(v) for k, v in files.items()}
        with (
            np.load(files["native"], allow_pickle=False) as a,
            np.load(files["cpu"], allow_pickle=False) as b,
        ):
            ref, cpu = dict(a), dict(b)
        np.testing.assert_array_equal(ref["actions"], matrix.short(name))
        level = SimpleNamespace(params=load(name)["env_params"])
        error = matrix.error(level, cpu["body"], ref["body"][:, :, row["ids"]])
        valid = (ref["valid"] & cpu["valid"])[: matrix.SHORT]
        assert valid.all()
        assert np.array_equal(ref["touched"][: matrix.SHORT], cpu["touched"][: matrix.SHORT])
        touched = (cpu["valid"] & cpu["touched"]) | (ref["valid"] & ref["touched"])
        affected = np.logical_or.accumulate(touched[: matrix.SHORT], axis=1)
        label = row["target"]
        is_contact = label == "contact"
        assert np.all(affected[:, 0] == is_contact)
        mask = valid & (affected == is_contact)
        group = row[label]
        assert group["traces"] == matrix.SHORT and group["decisions"] == int(mask.sum())
        p95 = np.percentile(error[: matrix.SHORT][mask].reshape(-1, 4), 95, axis=0)
        np.testing.assert_allclose(p95, [group["p95"][k] for k in matrix.FIELDS])
        result = [
            matrix.agreement(
                *(matrix.ending(x, i, level.params["max_timesteps"]) for x in (ref, cpu))
            )
            for i in range(matrix.SHORT)
        ]
        assert np.mean(result) == group["event_agreement"]
        assert group["passed"] == (
            max(p95) <= matrix.LIMITS[label]
            and (not is_contact or np.mean(result) >= matrix.LIMITS["agreement"])
        )


@pytest.mark.parametrize("name", ["m/arm_up", "m/h0_unicycle"])
def test_deterministic_ray_search(name):
    row = read(PROBE / "summary.json")["levels"][name]
    p = Placement(load(name))
    moves = p.touch() if row["target"] == "contact" else p.separate()
    assert moves == row["moves"]
