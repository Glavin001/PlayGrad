"""Reconcile original fixed geometry, forward kinematics and raw paired motion."""

import numpy as np

from playgrad.files import read, sha
from playgrad.physics import load
from playgrad.procedural import authored
from scripts import kinetix_matrix as matrix
from scripts.planar_pins import ARMS, GEARS, PREVIOUS, ROOT, pose, residual, sources
from scripts.planar_supplement import BASE, Placement


def test_layout_and_joint_residuals(tmp_path):
    data = read(ROOT / "summary.json")
    assert data["prior"] == sha(PREVIOUS)
    assert data["baseline"] == sha(BASE)
    assert data["sources"] == sources()
    assert set(data["levels"]) == set(read(PREVIOUS)["summary"]["fixed_pins"])
    for name, row in data["levels"].items():
        original = load(name)
        scene, _ = pose(name)
        assert residual(scene) == row["residual_probe"]
        assert max(residual(scene).values()) < 1e-6
        authored.save(tmp_path / "level.json", scene)
        assert sha(tmp_path / "level.json") == row["scene_sha256"]
        p = Placement(scene)
        source = Placement(original)
        np.testing.assert_array_equal(row["ids"], sorted(p.dynamic))
        with np.load(ROOT / "native" / (name + ".npz"), allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw["initial"][:, :3], p.pose.astype(np.float32))
        for a, b in zip(scene["env_state"]["joint"], original["env_state"]["joint"], strict=True):
            if a["active"]:
                if a["is_fixed_joint"]:
                    assert (
                        p.bodies[a["a_index"]]["angular_velocity"]
                        == p.bodies[a["b_index"]]["angular_velocity"]
                    )
                a["global_position"] = b["global_position"]
        for i, body in enumerate(p.bodies):
            if i in p.dynamic:
                for key in ("position", "rotation", "velocity", "angular_velocity"):
                    body[key] = source.bodies[i][key]
        # Only motion coordinates and velocities of dynamic bodies and
        # cached world anchors can change. Static objects match exactly.
        assert scene == original


def test_actual_regimes_from_original_and_cpu_archives():
    from playgrad.planar import PlanarLevel

    data = read(ROOT / "summary.json")
    assert data["thresholds"] == matrix.LIMITS
    for k, v in matrix.summarize(data["levels"]).items():
        assert data["summary"][k] == v
    assert data["summary"]["both_passed"] == 3
    for name, row in data["levels"].items():
        results = []
        for kind in ("native", "cpu"):
            path = ROOT / kind / (name + ".npz")
            assert sha(path) == row[kind]["sha256"]
            with np.load(path, allow_pickle=False) as raw:
                results.append(dict(raw))
        ref, cpu = results
        np.testing.assert_array_equal(ref["actions"], matrix.short(name))
        level = PlanarLevel(name, scene=pose(name)[0])
        assert matrix.check_reset(level, ref, ref["actions"]) == row["reset"]
        valid = ref["valid"][: matrix.SHORT]
        np.testing.assert_array_equal(valid, cpu["valid"][: matrix.SHORT])
        assert not ref["touched"][: matrix.SHORT, 0].any()
        for field in ("touched", "time", "done", "success"):
            np.testing.assert_array_equal(
                ref[field][: matrix.SHORT][valid], cpu[field][: matrix.SHORT][valid]
            )
        for field, key in (("touched", "first_touch"), ("success", "goal_decision")):
            passed = ref[field][: matrix.SHORT] & valid
            steps = np.where(passed.any(1), passed.argmax(1) + 1, 0)
            assert steps.tolist() == row["native"][key] == row["cpu"][key]
        affected = np.logical_or.accumulate(ref["touched"][: matrix.SHORT], axis=1)
        err = matrix.error(level, cpu["body"], ref["body"][:, :, row["ids"]])
        for label, mask in (("smooth", valid & ~affected), ("contact", valid & affected)):
            p95 = np.percentile(err[: matrix.SHORT][mask].reshape(-1, 4), 95, axis=0)
            np.testing.assert_allclose(p95, [row[label]["p95"][k] for k in matrix.FIELDS])
            assert p95.max() <= matrix.LIMITS[label]
        assert row["target"] == ("smooth" if name == GEARS else "contact")
        if name in ARMS:
            goals = row["native"]["goal_decision"]
            assert min(g for g in goals if g) > 1 and sum(g > 0 for g in goals) >= 30
