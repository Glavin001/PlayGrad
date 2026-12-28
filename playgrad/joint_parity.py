"""Optional MJCF connect rows from Jax2D's isolated linear joint recurrence.

Only the impedance and time constants of plain revolute anchor rows change.
Coupled bodies, off-axis impulses, warm starts and contacts remain the native
MuJoCo / NablaEngine solve. No added state or runtime correction.
"""

from copy import deepcopy
from math import sqrt
from xml.etree import ElementTree as ET

import mujoco as mj

from playgrad.levels import Level
from playgrad.physics import vector


def coefficients(params, iterations, mass_inv, invweight, *, target):
    """Match the scalar free-axis response at a fresh step, before warm starting.

    A Jax2D sweep maps anchor error e to (1-p)e and relative velocity u
    to (1-s)u - s*c*e. The engine then integrates the corrected pose.
    Euler integration has one degree of freedom here. Choose which response
    to preserve when a nonzero anchor error already exists.
    """
    h = params["dt"]
    s = params["joint_stiffness"]
    p = params["baumgarte_coefficient_joints_p"]
    c = params["baumgarte_coefficient_joints_v"]
    if target not in ("position", "velocity") or not (
        iterations > 0
        and h > 0
        and 0 < s < 1
        and 0 < p < 1
        and c > 0
        and mass_inv > 0
        and invweight > 0
    ):
        raise ValueError(
            "Expected an isolated translational projection and position or velocity target"
        )
    e, rho, beta = 1.0, 1.0, 0.0
    for _ in range(iterations):
        beta = (1 - s) * beta + s * c * e
        e *= 1 - p
        rho *= 1 - s
    # Let g be the constrained fraction A/(A+R), R = invweight*(1-d)/d.
    # Matching the free acceleration residual gives g=1-rho. With constant
    # impedance d, the engine uses b=2/(d*tc) and k=1/(d*tc*dr)^2.
    g = 1 - rho
    d = g * invweight / (g * invweight + rho * mass_inv)
    if not 1e-4 <= d <= 0.9999:
        raise ValueError("Impedance would hit the engine clamp")
    correction = h * beta + (1 - e if target == "position" else 0.0)
    # b*h = 1 and g*h²*k*d = correction.
    return (2 * h / d, sqrt(g * d / (4 * correction))), d


def joint_model(source: Level | str, *, target: str) -> Level:
    """Copy a full model, keeping controls, anchor geometry and all contact rows."""
    if type(source) is Level:
        level = deepcopy(source)
    elif isinstance(source, str):
        level = Level(source)
    else:
        raise TypeError("Expected a full Level or its ID")
    model = level.model
    root = ET.fromstring(level.xml)
    rows = root.findall("./equality/connect")
    if (
        not rows
        or len(rows) != len(level.joints)
        or model.neq != len(rows)
        or any(j["is_fixed_joint"] or j["motor_has_joint_limits"] for j in level.joints)
    ):
        raise ValueError("Expected only active unconstrained revolute joints")
    for i, (joint, row) in enumerate(zip(level.joints, rows, strict=True)):
        ids = [model.site_bodyid[model.site(row.get(key)).id] for key in ("site1", "site2")]
        w = float(model.body_invweight0[ids, 0].sum())
        a = sum(level.bodies[joint[key]]["inverse_mass"] for key in ("a_index", "b_index"))
        ref, d = coefficients(
            level.params, level.fixed["num_solver_iterations"], a, w, target=target
        )
        row.set("solref", vector(*ref))
        row.set("solimp", vector(d, d, *model.eq_solimp[i, 2:]))
    level.xml = ET.tostring(root, encoding="unicode")
    level.model = mj.MjModel.from_xml_string(level.xml)
    level.limitations.append(
        f"Connect gains match isolated axial {target} response. Coupled motion differs."
    )
    return level
