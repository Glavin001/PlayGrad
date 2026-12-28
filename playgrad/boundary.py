"""Optional collision rows for free Kinetix disks and neutral rectangular walls.

Only changes MJCF. Run the returned model through Level.step or the regular
NablaEngine FFI. The original level, policy, scene geometry and hard scoring
contacts stay intact. This is a normal-velocity approximation for isolated
impacts. Simultaneous contacts and the friction response can still differ.
"""

from copy import deepcopy
from xml.etree import ElementTree as ET

import mujoco as mj

from playgrad.levels import Level, ThrustLevel
from playgrad.physics import vector


def boundary_model(source: Level | str) -> Level:
    """Build a new full Level with the source contact slop on unactuated disks."""
    return _build(source, include_driven=False)


def _build(source: Level | str, *, include_driven: bool) -> Level:
    # include_driven is a diagnostic negative control, never a default.
    if isinstance(source, str):
        level = Level(source)
    elif type(source) in (Level, ThrustLevel):
        if len(set(source.shape_ids)) != len(source.shape_ids):
            raise ValueError("Expected the original Level before adding contact rows")
        level = deepcopy(source)
    else:
        raise TypeError("Expected a regular full Level or Kinetix level ID")
    root = ET.fromstring(level.xml)
    geoms = {g.get("name"): (b, g) for b in root.iter("body") for g in b.findall("geom")}
    fixed = {g.get("name"): g for g in root.find("worldbody").findall("geom")}
    contact = root.find("contact")
    p = level.params
    slop = p["slop"]
    # In the forest direct form k = -s0 / d² and b = -s1 / d. A normal
    # acceleration -k*d*pos - b*vel gives the Jax2D target velocity at h=dt
    # in the hard limit. NablaEngine clamps row impedance to this ceiling.
    d = 0.9999
    damping = -d / p["dt"]
    stiffness = -d * p["baumgarte_coefficient_collision"] / p["dt"] ** 2
    driven = {j[side] for j in level.joints for side in ("a_index", "b_index")}
    driven.update(t["object_index"] for t in level.thrusters)
    copies = {}
    for pair in list(contact):
        i, j = [int(pair.get(f"geom{k}").removeprefix("shape")) for k in (1, 2)]
        if i >= level.fixed["num_static_fixated_polys"] or j < level.fixed["num_polygons"]:
            continue
        wall, disk = level.bodies[i], level.bodies[j]
        if (
            wall["inverse_mass"]
            or wall["role"]
            or not disk["inverse_mass"]
            or fixed[f"shape{i}"].get("type") != "box"
            or min(wall["restitution"], disk["restitution"]) != 0
            or (not include_driven and j in driven)
            or not 0 < slop < disk["radius"]
        ):
            continue
        if j not in copies:
            # A concentric collision surface preserves the original first-touch
            # distance. Explicit pairs keep this row off all non-wall objects.
            # Integer ID ignores a leading zero for Engine.pair_products and rays.
            owner, sphere = geoms[f"shape{j}"]
            inner = deepcopy(sphere)
            inner.set("size", str(disk["radius"] - slop))
            inner.set("name", f"shape0{j}")
            inner.set("rgba", "0 0 0 0")
            owner.append(inner)
            copies[j] = inner.get("name")
        pair.set("solimp", vector(d, d, slop))
        pair.set("solref", vector(0, damping))
        push = deepcopy(pair)
        push.set("geom2", copies[j])
        push.set("solref", vector(stiffness, damping))
        contact.append(push)
    if copies:
        ET.indent(root)
        level.xml = ET.tostring(root, encoding="unicode")
        level.model = mj.MjModel.from_xml_string(level.xml)
        level.shape_ids = [
            int(level.model.geom(i).name.removeprefix("shape")) for i in range(level.model.ngeom)
        ]
        level.limitations.append(
            "Disk-wall contact counts can include both the surface and the inner bias row."
        )
    return level
