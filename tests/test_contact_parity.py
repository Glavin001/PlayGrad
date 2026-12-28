"""Verify the MJCF-only disk-wall correction and archived paired evidence."""

import hashlib

import mujoco as mj
import numpy as np
import pytest

from playgrad.boundary import boundary_model
from playgrad.engine import pair_products
from playgrad.files import read, sha
from playgrad.levels import Level
from scripts.contact_parity import JOBS, OUT, summary
from scripts.transfer_drift import DEST


@pytest.mark.parametrize(
    "level,extra", [("s/h4_thrust_aim", [5, 6]), ("s/h2_one_wheel_car", [6]), ("m/arm_left", [])]
)
def test_surface_preserves_role_pairs_actuators_and_inertia(level, extra):
    original = Level(level)
    before = original.xml
    modified = boundary_model(original)
    assert modified.xml == boundary_model(level).xml
    assert modified.model is not original.model and original.xml == before
    assert original.reset() == modified.reset()
    assert original.model.ngeom + len(extra) == modified.model.ngeom
    assert sorted(i for i in set(modified.shape_ids) if modified.shape_ids.count(i) > 1) == extra
    for key in ("body_mass", "body_inertia", "actuator_gear", "jnt_axis", "eq_data", "eq_solref"):
        np.testing.assert_array_equal(getattr(original.model, key), getattr(modified.model, key))

    def scoring(sim):
        roles = np.asarray(pair_products(sim.model, sim.scene))
        return sorted(
            (min(a, b), max(a, b), int(v))
            for i, j, v in zip(sim.model.pair_geom1, sim.model.pair_geom2, roles, strict=True)
            for a, b in [(sim.shape_ids[i], sim.shape_ids[j])]
            if v
        )

    assert scoring(original) == scoring(modified)
    if extra:
        with pytest.raises(ValueError, match="original Level"):
            boundary_model(modified)
    else:
        assert modified.xml == before


@pytest.mark.parametrize("depth", [-0.001, 0.005, 0.02])
def test_contact_surface_and_target_velocity(depth):
    level = boundary_model("s/h4_thrust_aim")
    model = level.model
    d = mj.MjData(model)
    d.qpos[:] = level.reset()["q"]
    # Move a single free disk on the floor, away from all other objects.
    slot = 3 * level.slots[5]
    floor = model.geom("shape0")
    height = floor.pos[1] + floor.size[1]
    d.qpos[slot : slot + 2] = [2.0, height + level.bodies[5]["radius"] - depth]
    d.qvel[slot + 1] = -1
    mj.mj_step(model, d)
    slop = level.params["slop"]
    expected = (
        level.params["baumgarte_coefficient_collision"]
        * max(depth - slop, 0.0)
        / level.params["dt"]
    )
    assert d.ncon == int(depth > 0) + int(depth > slop)
    if depth > 0:
        assert abs(d.qvel[slot + 1] - expected) < 0.0001
    else:
        assert d.qvel[slot + 1] < -1


def test_archived_reference_and_policy_coverage():
    archive = read(OUT / "audit.json")
    assert archive["engine"] == "1.0.5" and archive["boundary_sha256"] == sha(
        "playgrad/boundary.py"
    )
    for job in JOBS:
        record = archive["results"][job]
        assert sha(DEST / job / "drift.json") == record["source"]
        assert len(record["checks"]) == 22
        assert (
            record["models"]["free"]["xml"]
            == hashlib.sha256(boundary_model(record["task"]).xml.encode()).hexdigest()
        )
        for kind, model in record["models"].items():
            assert not model["codegen"]["gpu_verified"]
            assert model["codegen"]["engine"] == "1.0.5" and not model["codegen"]["warnings"]
            assert model["independent"]["attempts"] == 100
            for mode in ("closed", "open"):
                assert summary(record["checks"], f"{kind}_{mode}") == model[mode]
    h4 = archive["results"][JOBS[0]]["models"]
    assert len(h4["baseline"]["closed"]["different_outcomes"]) == 5
    assert h4["free"]["closed"]["different_outcomes"] == []
    assert h4["free"]["open"]["different_outcomes"] == []
    assert h4["free"]["independent"]["different_outcomes"] == []
    wheel = archive["results"][JOBS[1]]["models"]
    assert wheel["all_disks"]["open"]["completed"] == 17
    assert wheel["baseline"]["open"]["completed"] == 20
