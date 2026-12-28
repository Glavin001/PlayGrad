"""Analytic checks for the optional free-axis response and the real model packages."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from playgrad.engine import check_codegen
from playgrad.files import read, sha
from playgrad.joint_parity import coefficients, joint_model
from playgrad.levels import Level

WHEEL = "s/h2_one_wheel_car"
ARM = "m/arm_left"


@pytest.mark.parametrize("target", ["position", "velocity"])
@pytest.mark.parametrize("offset", [0.0, 0.017])
def test_free_axis_with_force(target, offset):
    wheel = Level(WHEEL)
    params = wheel.params
    n = wheel.fixed["num_solver_iterations"]
    h = params["dt"]
    # MuJoCo uses the full inverse mass for a simple slider.
    ref, d = coefficients(params, n, 0.5, 0.5, target=target)
    xml = f"""<mujoco>
        <option timestep="{h}" iterations="{n}"/>
        <worldbody>
          <site name="fixed"/>
          <body>
            <joint type="slide" axis="1 0 0"/>
            <inertial mass="2" pos="0 0 0" diaginertia="1 1 1"/>
            <site name="slider"/>
          </body>
        </worldbody>
        <equality><connect site1="slider" site2="fixed" solref="{ref[0]} {ref[1]}" solimp="{d} {d} .001"/></equality>
    </mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    assert model.body_invweight0[1, 0] == pytest.approx(0.5)
    data = mj.MjData(model)
    data.qpos[0] = offset
    data.qvel[0] = -0.3
    data.qfrc_applied[0] = 2.5
    # Source applies the external acceleration before the joint iterations.
    v = data.qvel[0] + 0.5 * h * data.qfrc_applied[0]
    e = offset
    for _ in range(n):
        v -= params["joint_stiffness"] * (v + params["baumgarte_coefficient_joints_v"] * e)
        e -= params["baumgarte_coefficient_joints_p"] * e
    mj.mj_step(model, data)
    if target == "velocity" or offset == 0.0:
        assert data.qvel[0] == pytest.approx(v, abs=1.0e-11)
    if target == "position" or offset == 0.0:
        assert data.qpos[0] == pytest.approx(e + h * v, abs=1.0e-11)


@pytest.mark.parametrize("name", [WHEEL, ARM])
@pytest.mark.parametrize("target", ["position", "velocity"])
def test_only_anchor_response_changes(name, target):
    original = Level(name)
    level = joint_model(original, target=target)
    assert original.xml == Level(name).xml
    assert original.reset() == level.reset()
    assert original.scene == level.scene
    assert original.xml != level.xml

    def other(xml):
        root = ET.fromstring(xml)
        for row in root.findall("./equality/connect"):
            row.attrib.pop("solimp", None)
            row.attrib.pop("solref")
        return ET.tostring(root)

    assert other(original.xml) == other(level.xml)
    assert check_codegen(level.model)["warnings"] == []
    np.testing.assert_array_equal(level.model.eq_solimp[:, 0], level.model.eq_solimp[:, 1])
    assert np.isfinite(level.step(level.reset(), np.zeros(6))["q"]).all()


def test_reject_wrong_target_and_missing_joint():
    with pytest.raises(ValueError):
        joint_model(WHEEL, target="other")
    with pytest.raises(ValueError):
        joint_model("s/h4_thrust_aim", target="velocity")


def test_audit_retains_regressions():
    audit = read("reports/official/joints/audit.json")
    assert audit["adapter_sha256"] == sha("playgrad/joint_parity.py")
    for level in audit["results"].values():
        assert len(level["checks"]) == 22
        assert len({model["scripted"]["actions"] for model in level["models"].values()}) == 1
        for model in level["models"].values():
            assert model["scripted"]["attempts"] == 100
            assert model["short"]["decisions"] == 256
            assert model["open"]["completed"] + len(model["open"]["prefixes"]) == 22
            assert model["closed"]["completed"] == 22
            assert model["codegen"]["engine"] == "1.0.5"
