"""Planar MJCF and CPU stepping for Kinetix's pinned handmade levels.

The Jax2D 1.0.1 motor law, binding semantics and Kinetix scoring follow the
MIT-licensed reference by Michael Matthews et al. See notices/Kinetix.txt.
This module never imports the reference simulator.
"""
from itertools import combinations
import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from playgrad.files import read, write
from playgrad.physics import event, load, vector
from playgrad import overlaps


def rotate(point, angle):
    x, y = point
    c, s = math.cos(angle), math.sin(angle)
    return np.array([x*c-y*s, x*s+y*c])


def collision_groups(bodies, joints):
    # Kinetix's loader recomputes the collision matrix from the connected
    # components, even for levels with a serialized collision matrix.
    groups = list(range(len(bodies)))
    for j in joints:
        a, b = groups[j["a_index"]], groups[j["b_index"]]
        groups = [a if entry == b else entry for entry in groups]
    return groups


def planar_body(world, b):
    """One joint per body for NablaEngine forest, in absolute (x,y,theta) order."""
    idx = b["id"]
    parent = world
    for k, (kind, axis) in enumerate((("slide", "1 0 0"), ("slide", "0 1 0"), ("hinge", "0 0 1"))):
        parent = ET.SubElement(parent, "body", name=f"body{idx}_{k}")
        ET.SubElement(parent, "joint", name=f"q{idx}_{k}", type=kind, axis=axis)
        mass, iz = (1e-8, 1e-8) if k < 2 else (1/b["inverse_mass"], 1/b["inverse_inertia"])
        ET.SubElement(parent, "inertial", pos="0 0 0", mass=str(mass), diaginertia=vector(.6*iz, .6*iz, iz))
    return parent


def add_shape(world, b, polygon, asset):
    dynamic = bool(b["inverse_mass"])
    parent = planar_body(world, b) if dynamic else world
    angle = 0. if dynamic else b["rotation"]
    pos = np.zeros(2) if dynamic else np.array(b["position"], dtype=float)
    if polygon:
        vertices = np.array(b["vertices"][:b["n_vertices"]])
        low, high = vertices.min(0), vertices.max(0)
        if len(vertices) == 4 and np.all((vertices == low) | (vertices == high)):
            pos += rotate((low+high)/2, angle)
            shape = dict(type="box", size=vector(*((high-low)/2), .15), euler=vector(0, 0, angle))
        else:
            # The generated ceiling is a trapezoid, unlike the saved level boxes.
            edges = np.roll(vertices, -1, axis=0)-vertices
            turns = edges[:, 0]*np.roll(edges[:, 1], -1)-edges[:, 1]*np.roll(edges[:, 0], -1)
            if not (np.all(turns > 0) or np.all(turns < 0)):
                raise ValueError(f"Expected a strictly convex polygon {b['id']}")
            name = f"prism{b['id']}"
            xyz = [v for z in (-.15, .15) for x, y in vertices for v in (x, y, z)]
            ET.SubElement(asset, "mesh", name=name, vertex=vector(*xyz))
            shape = dict(type="mesh", mesh=name, euler=vector(0, 0, angle))
    else:
        shape = dict(type="sphere", size=str(b["radius"]))
    ET.SubElement(parent, "geom", name=f"shape{b['id']}", pos=vector(*pos, 0),
                  contype="0", conaffinity="0", **shape)
    return parent


def add_link(equality, tendon, parents, bodies, idx, joint):
    """Preserve both local anchors. Relations constrain b.theta - a.theta."""
    terms = []
    offset = joint["rotation"]
    for side, sign in (("a", -1), ("b", 1)):
        i = joint[f"{side}_index"]
        b = bodies[i]
        anchor = joint[f"{side}_relative_pos"]
        if b["inverse_mass"]:
            terms.append((f"q{i}_2", sign))
        else:
            anchor = b["position"] + rotate(anchor, b["rotation"])
            offset -= sign*b["rotation"]
        ET.SubElement(parents[i], "site", name=f"link{idx}{side}", pos=vector(*anchor, 0),
                      size=".001", rgba="0 0 0 0")
    ET.SubElement(equality, "connect", site1=f"link{idx}a", site2=f"link{idx}b", solref=".034 1")
    if joint["is_fixed_joint"]:
        # -qa + qb = offset, or a single angle against a static shape.
        ref = dict(joint1=terms[0][0], polycoef=vector(terms[0][1]*offset, 1, 0, 0, 0))
        if len(terms) == 2:
            ref["joint2"] = terms[1][0]
        ET.SubElement(equality, "joint", **ref)
    elif joint["motor_has_joint_limits"]:
        bounds = vector(offset+joint["min_rotation"], offset+joint["max_rotation"])
        fixed = ET.SubElement(tendon, "fixed", limited="true", range=bounds)
        for name, coefficient in terms:
            ET.SubElement(fixed, "joint", joint=name, coef=str(coefficient))


class Level:
    """A source-indexed scene. q, v and warm have three entries per moving shape."""
    backend = "mujoco_cpu"

    def __init__(self, level_id, *, scene=None):
        self.level_id = level_id
        self.scene = load(level_id) if scene is None else scene
        self.params = self.scene["env_params"]
        self.fixed = self.scene["static_env_params"]
        s = self.scene["env_state"]
        self.bodies = s["polygon"] + s["circle"]
        self.active = [b for b in self.bodies if b["active"]]
        self.moving = [b for b in self.active if b["inverse_mass"]]
        self.slots = {b["id"]: i for i, b in enumerate(self.moving)}
        self.joints = [j for j in s["joint"] if j["active"]]
        self.thrusters = [t for t in s["thruster"] if t["active"]]
        self.goal_pairs = [(a["id"], b["id"]) for a, b in combinations(self.active, 2)
                           if a["role"] * b["role"] == 2 and
                           b["id"] >= self.fixed.get("num_static_fixated_polys", 0)]
        self.limitations = [
            "MuJoCo soft contacts and warm starts differ from Jax2D sequential impulses.",
            "Box and sphere contact geometry is three dimensional. Motion is planar.",
            "Each translational carrier adds 1e-8 mass.",
        ]
        if self.joints:
            self.limitations.append("Soft anchor and rotation equalities replace Jax2D positional corrections.")
        if any(j["motor_has_joint_limits"] for j in self.joints):
            self.limitations.append("Soft fixed-tendon bounds approximate joint stop impulses.")
        self.xml = self._mjcf()
        self.model = mj.MjModel.from_xml_string(self.xml)
        self.shape_ids = [int(self.model.geom(i).name.removeprefix("shape")) for i in range(self.model.ngeom)]
        self.score_pairs = overlaps.score_pairs(self)
        if self.model.nv != 3*len(self.moving) or self.model.nu != self.model.nv:
            raise ValueError("Missing planar degrees of freedom or actuators")

    def _mjcf(self):
        s = self.scene["env_state"]
        root = ET.Element("mujoco", model=self.level_id)
        ET.SubElement(root, "compiler", angle="radian")
        ET.SubElement(root, "option", timestep=str(self.params["dt"]), gravity=vector(*s["gravity"], 0),
                      integrator="Euler", iterations=str(self.fixed["num_solver_iterations"]))
        world = ET.SubElement(root, "worldbody")
        asset = ET.Element("asset")
        parents = {b["id"]: add_shape(world, b, b["id"] < len(s["polygon"]), asset) for b in self.active}
        if len(asset):
            root.append(asset)
        groups = collision_groups(self.bodies, self.joints)
        contact = ET.SubElement(root, "contact")
        for a, b in combinations(self.active, 2):
            i, j = a["id"], b["id"]
            modes = (a["collision_mode"], b["collision_mode"])
            if not (a["inverse_mass"] or b["inverse_mass"]) or (0 in modes and 2 not in modes):
                continue
            if groups[i] == groups[j]:
                continue
            mu = math.hypot(a["friction"], b["friction"]) * self.params["base_friction"]
            ET.SubElement(contact, "pair", geom1=f"shape{i}", geom2=f"shape{j}",
                          friction=vector(mu, mu, .005, .0001, .0001), solref=".034 1")
        equality = ET.SubElement(root, "equality")
        tendon = ET.SubElement(root, "tendon")
        for idx, joint in enumerate(self.joints):
            if joint["a_index"] not in self.slots and joint["b_index"] not in self.slots:
                self.limitations.append(f"Joint {idx} links two fixed bodies and cannot change their pose.")
                continue
            add_link(equality, tendon, parents, self.bodies, idx, joint)
        actuators = ET.SubElement(root, "actuator")
        for b in self.moving:
            for k in range(3):
                ET.SubElement(actuators, "motor", joint=f"q{b['id']}_{k}", gear="1")
        ET.indent(root)
        return ET.tostring(root, encoding="unicode")

    def reset(self):
        q = [[*b["position"], b["rotation"]] for b in self.moving]
        v = [[*b["velocity"], b["angular_velocity"]] for b in self.moving]
        return dict(q=np.ravel(q).tolist(), v=np.ravel(v).tolist(), warm=[0.]*self.model.nv,
                    step=0, distance=-1., score=0., terminated=False, truncated=False,
                    event=0, reward=0., contacts=[])

    def _position(self, q, idx):
        if idx not in self.slots:
            return np.array(self.bodies[idx]["position"])
        start = 3*self.slots[idx]
        return q[start:start+2]

    def clip(self, q, v, xp=np):
        p = self.params
        limit = xp.asarray([p["clip_velocity"], p["clip_velocity"], p["clip_angular_velocity"]], v.dtype)
        qr = q.reshape((*q.shape[:-1], -1, 3))
        xy = xp.clip(qr[..., :2], -p["clip_position"], p["clip_position"])
        return (xp.concatenate([xy, qr[..., 2:]], -1).reshape(q.shape),
                xp.clip(v.reshape(qr.shape), -limit, limit).reshape(v.shape))

    def distance(self, q, xp=np):
        def position(i):
            if i not in self.slots:
                return xp.asarray(self.bodies[i]["position"], q.dtype)
            start = self.slots[i]*3
            return q[..., start:start+2]
        return sum((xp.linalg.norm(position(i)-position(j), axis=-1) for i, j in self.goal_pairs),
                   xp.zeros(q.shape[:-1], q.dtype))

    def outcome(self, step, result, previous, distance, xp=np):
        terminated = result != 0
        truncated = (step >= self.params["max_timesteps"]) & (result == 0)
        reward = result + xp.where(previous == -1, 0., (previous-distance)*self.params["dense_reward_scale"])
        return terminated, truncated, reward, xp.where(terminated | truncated, -1., distance)

    def _angle(self, q, idx):
        return q[..., 3*self.slots[idx]+2] if idx in self.slots else self.bodies[idx]["rotation"]

    def _omega(self, v, idx):
        return v[..., 3*self.slots[idx]+2] if idx in self.slots else 0.

    def controls(self, q, v, action, xp=np):
        """Map six Kinetix inputs to generalized forces. xp can also be jax.numpy."""
        p = self.params
        tau = [action[..., 0]*0. for _ in range(self.model.nu)]
        for joint in self.joints:
            if not joint["motor_on"] or joint["is_fixed_joint"]:
                continue
            i, j = joint["a_index"], joint["b_index"]
            if i not in self.slots and j not in self.slots:
                continue
            u = xp.clip(action[..., joint["motor_binding"]], -1., 1.)
            if joint.get("motor_auto", False):
                u = xp.ones_like(u)
            mass = 1/(self.bodies[i]["inverse_inertia"] + self.bodies[j]["inverse_inertia"])
            diff = self._omega(v, j)-self._omega(v, i)-joint["motor_speed"]*u*p["base_motor_speed"]
            torque = p["base_motor_power"]*joint["motor_power"]*mass*xp.tanh(diff*p["motor_decay_coefficient"])
            if joint["motor_has_joint_limits"]:
                rel = self._angle(q, j)-self._angle(q, i)-joint["rotation"]
                margin = p["motor_joint_limit"]
                bias = rel-xp.clip(rel, joint["min_rotation"]+margin, joint["max_rotation"]-margin)
                fade = xp.maximum(0., 1.-xp.abs(bias)/margin)
                torque = torque*xp.where(xp.sign(bias) != xp.sign(u), 1., fade)
            torque = xp.where(u == 0., 0., torque)
            if i in self.slots:
                tau[3*self.slots[i]+2] += torque
            if j in self.slots:
                tau[3*self.slots[j]+2] -= torque
        for thr in self.thrusters:
            if thr["object_index"] not in self.slots:
                continue  # a fixed body has zero inverse mass and inverse inertia
            k = 3*self.slots[thr["object_index"]]
            u = xp.clip(action[..., self.fixed["num_motor_bindings"] + thr["thruster_binding"]], 0., 1.)
            force = u*thr["power"]*p["base_thruster_power"]
            r = thr["rotation"]
            x, y = thr["relative_position"]
            tau[k] += force*xp.cos(q[..., k+2]+r)
            tau[k+1] += force*xp.sin(q[..., k+2]+r)
            tau[k+2] += force*(x*math.sin(r)-y*math.cos(r))
        return xp.stack(tau, axis=-1) if tau else action[..., :0]

    def step(self, state, action, *, on_substep=None):
        if state["terminated"] or state["truncated"]:
            raise ValueError("reset after episode end")
        a = np.asarray(action, dtype=float)
        if a.shape != (6,) or not np.isfinite(a).all():
            raise ValueError("expected six finite controls")
        p = self.params
        d = mj.MjData(self.model)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = state["q"], state["v"], state["warm"]
        pairs, result = [], 0
        for _ in range(self.fixed["frame_skip"]):
            # Jax2D computes the manifold on the incoming pose, before integration.
            before = d.qpos.copy() if self.score_pairs and not result else None
            d.ctrl[:] = self.controls(d.qpos, d.qvel, a)
            mj.mj_step(self.model, d)
            if any(w.number for w in d.warning):
                raise FloatingPointError("MuJoCo solver warning or implicit reset")
            d.qpos[:], d.qvel[:] = self.clip(d.qpos, d.qvel)
            contacts = [[self.shape_ids[g] for g in c.geom] for c in d.contact if c.dist <= 0]
            pairs.extend(contacts)
            if on_substep is not None:
                on_substep(d.qpos.copy(), d.qvel.copy(), [pair.copy() for pair in contacts])
            if not result:
                result = event((self.bodies[i]["role"], self.bodies[j]["role"]) for i, j in contacts)
                if before is not None:
                    result = int(overlaps.include(self, before, result))
                distance = self.distance(d.qpos)
        step = state["step"]+1
        ended, truncated, reward, distance = self.outcome(step, result, state["distance"], distance)
        return dict(q=d.qpos.tolist(), v=d.qvel.tolist(), warm=d.qacc_warmstart.tolist(),
                    step=step, distance=float(distance),
                    score=state["score"]+float(reward), terminated=bool(ended), truncated=bool(truncated),
                    event=result, reward=float(reward), contacts=pairs)


class ThrustLevel(Level):
    """Only reset variants and a constant-action convenience rollout are specific to h4."""

    def reset(self, gap=None):
        state = super().reset()
        if gap is not None:
            q = state["q"]
            q[self.slots[6]*3] = q[self.slots[4]*3]-gap
        return state

    def episode(self, strength, gap=None):
        state = self.reset(gap)
        while not (state["terminated"] or state["truncated"]):
            state = self.step(state, [0, 0, 0, 0, strength, 0])
            yield state


def anchor_error(level, q):
    """Worst separation of a pair of matching anchors, in Kinetix world units."""
    def anchor(joint, side):
        i = joint[f"{side}_index"]
        return level._position(q, i) + rotate(joint[f"{side}_relative_pos"], level._angle(q, i))

    return max((float(np.linalg.norm(anchor(j, "a") - anchor(j, "b"))) for j in level.joints),
               default=0.)


def rollout(level, action, length=8):
    state = level.reset()
    initial = np.asarray(state["q"])
    max_drift = anchor_error(level, initial)
    max_displacement = max_force = 0.
    for _ in range(length):
        q, v = np.asarray(state["q"]), np.asarray(state["v"])
        controls = level.controls(q, v, np.asarray(action))
        max_force = max(max_force, float(np.max(np.abs(controls), initial=0.)))
        state = level.step(state, action)
        if not all(np.isfinite(state[k]).all() for k in ("q", "v", "warm", "reward", "distance")):
            raise FloatingPointError("non-finite trajectory")
        q = np.asarray(state["q"])
        max_drift = max(max_drift, anchor_error(level, q))
        delta = (q-initial).reshape(-1, 3)[:, :2]
        max_displacement = max(max_displacement, float(np.linalg.norm(delta, axis=-1).max(initial=0.)))
        if state["terminated"] or state["truncated"]:
            break
    return dict(steps=state["step"], event=state["event"], score=state["score"],
                max_displacement=max_displacement, peak_abs_control=max_force, max_anchor_error=max_drift)


def main():
    import hashlib
    import nablaengine
    from nablaengine.model.capability import check_forest

    actions = dict(idle=[0.]*6, forward=[.7]*4+[.8, .25], reverse=[-.7]*4+[.25, .8])
    levels = {}
    for name in read("locks/inventory.json")["kinetix"]:
        row = levels[name] = dict(mujoco_cpu=False, forest_supported=False, gpu_verified=False)
        try:
            level = Level(name)
            model = level.model
            row.update(dynamic_ids=list(level.slots), actuators=model.nu, pairs=model.npair,
                       links=len(level.joints), fixed=sum(j["is_fixed_joint"] for j in level.joints),
                       limits=model.ntendon, thrusters=len(level.thrusters), limitations=level.limitations,
                       model_sha256=hashlib.sha256(level.xml.encode()).hexdigest())
            if model.neq != row["links"] + row["fixed"] or model.ntendon != sum(
                j["motor_has_joint_limits"] and not j["is_fixed_joint"] for j in level.joints
            ):
                raise ValueError("constraint count mismatch")
            report = check_forest(model, foot_pairs=[])
            row.update(forest_supported=report.ok(), rejected=[str(x) for x in report.errors()],
                       warnings=[str(x) for x in report.warnings()])
            row["traces"] = {label: rollout(level, action) for label, action in actions.items()}
            row["mujoco_cpu"] = True
        except Exception as exc:
            row["error"] = repr(exc)
            print(name, exc)
    summary = {key: sum(v[key] for v in levels.values())
               for key in ("mujoco_cpu", "forest_supported", "gpu_verified")}
    write("reports/levels.json", dict(mujoco=mj.__version__, nablaengine=nablaengine.__version__,
                                     actions=actions, summary=summary, levels=levels))
    print(summary)
    if summary["mujoco_cpu"] != len(levels) or summary["forest_supported"] != len(levels):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
