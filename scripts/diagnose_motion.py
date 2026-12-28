"""CPU-only attribution of the frozen eight-decision motion errors.

The joint-only diagnostic below follows jax2d 1.0.1 joint.py (Michael Matthews,
MIT, notices/Kinetix.txt). It is deliberately isolated from the production step.
"""
from pathlib import Path
import math

import mujoco as mj
import numpy as np

from playgrad.files import read, sha, write
from playgrad.levels import Level, anchor_error, rotate
from playgrad.motion import ACTIONS, paired


def cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def source_mass(level, body):
    """Independent planar geometry check for rectangles and Jax2D disks."""
    d = body["density"]
    if body["id"] >= level.fixed["num_polygons"]:
        mass = math.pi*d*body["radius"]**2
        return mass, mass*body["radius"]**2/4
    corners = np.asarray(body["vertices"][:body["n_vertices"]])
    w, h = np.ptp(corners, axis=0)
    mass = d*w*h
    return mass, mass*(w*w+h*h)/12


def mass_check(level):
    """Compare matrix in the generalized coordinates used for action integration."""
    d = mj.MjData(level.model)
    state = level.reset()
    d.qpos[:], d.qvel[:] = state["q"], state["v"]
    mj.mj_forward(level.model, d)
    matrix = np.empty((level.model.nv, level.model.nv))
    mj.mj_fullM(level.model, d, matrix)
    target = np.array([(1/b["inverse_mass"], 1/b["inverse_mass"], 1/b["inverse_inertia"])
                       for b in level.moving])
    expected = np.array([source_mass(level, b) for b in level.moving])
    measured = matrix.diagonal().reshape(-1, 3)
    carriers = np.array([2e-8, 1e-8, 0.])
    return dict(bodies=len(level.moving),
                max_relative_mass_error=float(abs(measured[:, :2]/target[:, :2]-1).max()),
                max_relative_inertia_error=float(abs(measured[:, 2]/target[:, 2]-1).max()),
                max_absolute_after_carriers=float(abs(measured-target-carriers).max()),
                max_off_diagonal=float(abs(matrix-np.diag(matrix.diagonal())).max()),
                max_relative_density_mass_error=float(abs(expected[:, 0]/target[:, 0]-1).max()),
                max_relative_density_inertia_error=float(abs(expected[:, 1]/target[:, 2]-1).max()),
                max_anchor_error=float(anchor_error(level, d.qpos)),
                deepest_overlap=max((-float(c.dist) for c in d.contact), default=0.))


def joint_only(level, action, steps, *, warm=True, position=True, iterations=None):
    """Apply production forces and an independent contact-free sequential joint solve.

    Only selected free-moving chains are used. A static anchor or a collision
    requires a different probe. This probe substitutes joint impulses for soft
    constraints to isolate the contribution of the constraint solver.
    """
    p = level.params
    state = level.reset()
    q = np.array(state["q"]).reshape(-1, 3)
    v = np.array(state["v"]).reshape(-1, 3)
    inv = np.array([[b["inverse_mass"]]*2 + [b["inverse_inertia"]] for b in level.moving])
    cache = np.array([[*j["acc_impulse"], j["acc_r_impulse"]] for j in level.joints]).reshape(-1, 3)
    output = []
    for _ in range(steps):
        for _ in range(level.fixed["frame_skip"]):
            ctrl = level.controls(q.ravel(), v.ravel(), np.asarray(action)).reshape(-1, 3)
            v += ctrl*inv*p["dt"]
            v[:, :2] += np.array(level.scene["env_state"]["gravity"])*p["dt"]
            links = []
            for k, joint in enumerate(level.joints):
                a, b = [level.slots[joint[f"{side}_index"]] for side in ("a", "b")]
                ra = rotate(joint["a_relative_pos"], q[a, 2])
                rb = rotate(joint["b_relative_pos"], q[b, 2])
                links.append((a, b, ra, rb, joint))
                if warm:
                    impulse = cache[k, :2]
                    for i, r, sign in ((a, ra, 1), (b, rb, -1)):
                        v[i, :2] += sign*inv[i, 0]*impulse
                        v[i, 2] += sign*inv[i, 2]*(cross(r, impulse)+cache[k, 2])
            for _ in range(iterations or level.fixed["num_solver_iterations"]):
                for k, (a, b, ra, rb, joint) in enumerate(links):
                    mass = inv[a, 0]+inv[b, 0]
                    pa, pb = q[a, :2]+ra, q[b, :2]+rb
                    anchor = (pa*inv[b, 0]+pb*inv[a, 0])/mass

                    def velocity(i):
                        r = anchor-q[i, :2]
                        return v[i, :2]+v[i, 2]*np.array([-r[1], r[0]])

                    rel = velocity(b)-velocity(a)
                    direction = rel/(np.linalg.norm(rel) or 1.)
                    denom = mass + inv[a, 2]*cross(ra, direction)**2 + inv[b, 2]*cross(rb, direction)**2
                    impulse = p["joint_stiffness"]*(rel+p["baumgarte_coefficient_joints_v"]*(pb-pa))/denom
                    cache[k, :2] += impulse
                    for i, r, sign in ((a, ra, 1), (b, rb, -1)):
                        v[i, :2] += sign*inv[i, 0]*impulse
                        v[i, 2] += sign*inv[i, 2]*cross(r, impulse)
                        if position:
                            q[i, :2] += sign*inv[i, 0]*p["baumgarte_coefficient_joints_p"]*(pb-pa)/mass
                    theta = q[b, 2]-q[a, 2]-joint["rotation"]
                    omega = v[b, 2]-v[a, 2]
                    if joint["is_fixed_joint"]:
                        target = omega+p["baumgarte_coefficient_fjoint_av"]*theta
                    else:
                        gap = theta-np.clip(theta, joint["min_rotation"], joint["max_rotation"])
                        if not joint["motor_has_joint_limits"] or gap == 0 or np.sign(gap) != np.sign(omega):
                            continue
                        target = omega+p["baumgarte_coefficient_rjoint_limit_av"]*gap
                    impulse = target/(inv[a, 2]+inv[b, 2])
                    v[a, 2] += impulse*inv[a, 2]
                    v[b, 2] -= impulse*inv[b, 2]
                    if joint["is_fixed_joint"]:
                        cache[k, 2] += impulse
            q += p["dt"]*v
            q, v = level.clip(q, v)
        output.append(np.column_stack([q, v]))
    return np.stack(output)


def peak(level, reference, trial):
    target = reference[:len(trial), :-2].reshape(len(trial), -1, 6)[:, list(level.slots)]
    e = trial-target
    return np.maximum.reduce([np.linalg.norm(e[:, :, :2], axis=-1)/np.sqrt(50),
                              abs((e[:, :, 2]+np.pi) % (2*np.pi)-np.pi)/np.pi,
                              np.linalg.norm(e[:, :, 3:5], axis=-1)/level.params["clip_velocity"],
                              abs(e[:, :, 5])/level.params["clip_angular_velocity"]]).max(axis=1).tolist()


def analyze():
    source = Path("reports/motion.json")
    baseline = read(source)
    cases = []
    masses = {}
    probes = {}
    with np.load("fixtures/motion.npz") as native:
        for name, records in baseline["levels"].items():
            level = Level(name)
            masses[name] = mass_check(level)
            for i, (key, action) in enumerate(ACTIONS.items()):
                record = records[key]
                worst = max(record["p95"], key=record["p95"].get)
                error = record["p95"][worst]
                if error <= .05:
                    continue
                first = next(r["step"] for r in record["rows"] if r["peak"] > .05)
                contact = next((r["step"] for r in record["rows"] if r["contacts"]), None)
                cases.append(dict(level=name, action=key, max_p95=error, channel=worst,
                                  joints=len(level.joints), first_over_threshold=first,
                                  first_mujoco_contact=contact, precedes_contact=contact is None or first < contact,
                                  initial_overlap=masses[name]["deepest_overlap"]))
        for name, count in (("l/mjc_hopper", 2), ("l/mjc_walker", 2), ("l/h6_lorry", 4),
                            ("m/h15_thrustshoot", 1)):
            level = Level(name)
            reference = native[name][1]
            action = ACTIONS["mixed"]
            probe = probes[name] = {}
            rows = baseline["levels"][name]["mixed"]["rows"][:count]
            assert not any(r["contacts"] for r in rows)
            probe["baseline"] = [r["peak"] for r in rows]
            level.model.eq_solimp[:, :2] = .999
            probe["stiffer_equality"] = [r["peak"] for r in paired(level, reference, action)["rows"][:count]]
            for variant, kw in [("sequential", {}), ("cold_start", {"warm": False}),
                                ("no_position_correction", {"position": False}), ("100_iterations", {"iterations": 100})]:
                probe[variant] = peak(level, reference, joint_only(level, action, count, **kw))
    maxima = {k: max(v[k] for v in masses.values()) for k in next(iter(masses.values())) if k != "bodies"}
    summary = dict(levels=len(masses), bodies=sum(row["bodies"] for row in masses.values()),
                   over_five_percent=len(cases), first_peak_before_mujoco_contact=sum(r["precedes_contact"] for r in cases),
                   maxima=maxima)
    write("reports/diagnosis-motion.json", dict(
        baseline_sha256=sha(source), fixture_sha256=sha("fixtures/motion.npz"), summary=summary,
        scope="Peak uses any body, normalized by motion.py. Outliers use the full trajectory's worst p95 channel.",
        limits=["No-contact probes use mixed actions and short prefixes only. They omit contacts.",
                "Contact onset is measured on the MuJoCo side. Ordering alone does not establish cause.",
                "Density estimates use Jax2D disk inertia m*r^2/4 and rectangular area moments.",
                "Stiffer equality changes only the first two impedance terms to .999."],
        outliers=cases, inertia=masses, peak_by_decision=probes))
    return summary


if __name__ == "__main__":
    print(analyze())
