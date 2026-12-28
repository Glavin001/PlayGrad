"""Opt-in joint impulse candidate, separate from the primary CPU and GPU paths.

Sequential projections adapted from Jax2D 1.0.1 joint.py and engine.py
(Michael Matthews, MIT, notices/Kinetix.txt). This module has no Jax2D dependency.
"""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from playgrad.levels import Level
from playgrad.physics import event


def initial_impulses(level, xp=np):
    """One (x, y, angular) accumulated impulse per active joint, in source order."""
    return xp.asarray([[*j["acc_impulse"], j["acc_r_impulse"]] for j in level.joints]).reshape(-1, 3)


def cross(a, b):
    return a[0]*b[1]-a[1]*b[0]


def project(level, q, v, cache, xp=np):
    """Project one world's velocities after gravity and motors. Batch with jax.vmap.

    Returns new q, v and the next cache. Does not integrate or resolve collisions.
    """
    if not level.joints or not level.moving:
        return q, v, cache
    p = level.params
    static = level.fixed
    dtype = q.dtype
    slots = list(level.slots)
    # Use source IDs internally. Fixed anchors do not have generalized coordinates.
    poses, speeds = [], []
    for body in level.bodies:
        idx = level.slots.get(body["id"])
        if idx is None:
            poses.append(xp.asarray([*body["position"], body["rotation"]], dtype=dtype))
            speeds.append(xp.asarray([*body["velocity"], body["angular_velocity"]], dtype=dtype))
        else:
            poses.append(q[3*idx:3*idx+3])
            speeds.append(v[3*idx:3*idx+3])

    def radius(i, point):
        c, s = xp.cos(poses[i][2]), xp.sin(poses[i][2])
        return xp.stack((c*point[0]-s*point[1], s*point[0]+c*point[1]))

    def join(xy, theta):
        return xp.stack((xy[0], xy[1], theta))

    def add_impulse(vel, i, r, linear, angular, sign):
        body = level.bodies[i]
        delta = join(body["inverse_mass"]*linear,
                     body["inverse_inertia"]*(cross(r, linear)+angular))
        vel[i] = vel[i] + sign*delta

    links = []
    for k, j in enumerate(level.joints):
        a, b = j["a_index"], j["b_index"]
        if a not in level.slots and b not in level.slots:
            continue
        ra = radius(a, j["a_relative_pos"])
        rb = radius(b, j["b_relative_pos"])
        links.append((k, j, a, b, ra, rb))
        if static["do_warm_starting"]:
            add_impulse(speeds, a, ra, cache[k, :2], cache[k, 2], 1.)
            add_impulse(speeds, b, rb, cache[k, :2], cache[k, 2], -1.)

    def sweep(_, carry):
        pose, vel, impulse = map(list, carry)
        for k, j, a, b, ra, rb in links:
            ma, mb = level.bodies[a]["inverse_mass"], level.bodies[b]["inverse_mass"]
            ia, ib = level.bodies[a]["inverse_inertia"], level.bodies[b]["inverse_inertia"]
            pa, pb = pose[a][:2]+ra, pose[b][:2]+rb
            anchor = (pa*mb+pb*ma)/(ma+mb)

            def speed(i):
                r = anchor-pose[i][:2]
                return vel[i][:2]+vel[i][2]*xp.stack((-r[1], r[0]))

            relative = speed(b)-speed(a)
            squared = relative @ relative
            # A finite derivative at rest, including reverse mode.
            direction = relative/xp.sqrt(xp.where(squared == 0, 1., squared))
            denom = ma+mb+ia*cross(ra, direction)**2+ib*cross(rb, direction)**2
            linear = (relative+p["baumgarte_coefficient_joints_v"]*(pb-pa))*p["joint_stiffness"]/denom
            add_impulse(vel, a, ra, linear, 0., 1.)
            add_impulse(vel, b, rb, linear, 0., -1.)
            shift = join((pb-pa)*p["baumgarte_coefficient_joints_p"]/(ma+mb), 0.)
            pose[a] = pose[a]+ma*shift
            pose[b] = pose[b]-mb*shift
            theta = pose[b][2]-pose[a][2]-j["rotation"]
            omega = vel[b][2]-vel[a][2]
            if j["is_fixed_joint"]:
                angular = (omega+p["baumgarte_coefficient_fjoint_av"]*theta)/(ia+ib)
            elif j["motor_has_joint_limits"]:
                gap = theta-xp.clip(theta, j["min_rotation"], j["max_rotation"])
                separating = (gap != 0) & (xp.sign(omega) == xp.sign(gap))
                angular = xp.where(separating, (omega+p["baumgarte_coefficient_rjoint_limit_av"]*gap)/(ia+ib), 0.)
            else:
                angular = 0.
            rotation = xp.stack((0., 0., angular))
            vel[a] = vel[a]+ia*rotation
            vel[b] = vel[b]-ib*rotation
            impulse[k] = join(impulse[k][:2]+linear,
                              impulse[k][2]+angular if j["is_fixed_joint"] else 0.)
        return tuple(pose), tuple(vel), tuple(impulse)

    carry = tuple(poses), tuple(speeds), tuple(cache)
    iterations = static["num_solver_iterations"]
    if xp is np:
        for i in range(iterations):
            carry = sweep(i, carry)
    else:
        import jax
        carry = jax.lax.fori_loop(0, iterations, sweep, carry)
    pose, vel, impulse = carry
    return (xp.concatenate([pose[i] for i in slots]), xp.concatenate([vel[i] for i in slots]),
            xp.stack(impulse))


def prepare(level, q, v, action, cache, xp=np):
    """Apply motors, planar gravity and joint impulses before a contact-only integration."""
    if not level.moving:
        return q, v, cache
    inv = xp.asarray([[b["inverse_mass"]]*2+[b["inverse_inertia"]] for b in level.moving], dtype=q.dtype)
    gravity = xp.asarray([*level.scene["env_state"]["gravity"], 0.], dtype=q.dtype)
    controls = level.controls(q, v, action, xp).reshape(-1, 3)
    speed = v+level.params["dt"]*(controls*inv+gravity).reshape(-1)
    return project(level, q, speed, cache, xp)


class ProjectedLevel(Level):
    """Experimental split solve. MuJoCo integrates and resolves contacts after the joint pass.

    The reference interleaves contact and joint passes. Splitting them can regress contacts.
    No change is made to levels without active joints.
    """
    backend = "mujoco_cpu_split_joints"

    def _mjcf(self):
        xml = super()._mjcf()
        if not self.joints:
            return xml
        root = ET.fromstring(xml)
        # The projection already applied joint limits, anchors and gravity.
        for tag in ("equality", "tendon"):
            root.remove(root.find(tag))
        root.find("option").set("gravity", "0 0 0")
        self.limitations = [s for s in self.limitations if not s.startswith("Soft ")]
        self.limitations.append("Sequential joint solve precedes the MuJoCo contact solve.")
        return ET.tostring(root, encoding="unicode")

    def reset(self):
        state = super().reset()
        if self.joints:
            state["joint_impulses"] = initial_impulses(self).tolist()
        return state

    def _model_for_pose(self, q):
        return self.model

    def step(self, state, action):
        if not self.joints:
            return super().step(state, action)
        if state["terminated"] or state["truncated"]:
            raise ValueError("reset after episode end")
        a = np.asarray(action, dtype=float)
        if a.shape != (6,) or not np.isfinite(a).all():
            raise ValueError("expected six finite controls")
        q, v, warm = state["q"], state["v"], state["warm"]
        cache = np.asarray(state["joint_impulses"])
        contacts, result = [], 0
        for _ in range(self.fixed["frame_skip"]):
            model = self._model_for_pose(q)
            d = mj.MjData(model)
            d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = q, v, warm
            if model is self.model:
                d.qpos[:], d.qvel[:], cache = prepare(self, d.qpos, d.qvel, a, cache)
            else:
                d.ctrl[:] = self.controls(d.qpos, d.qvel, a)
                cache = np.zeros_like(cache)
            mj.mj_step(model, d)
            if any(w.number for w in d.warning):
                raise FloatingPointError("MuJoCo solver warning or implicit reset")
            d.qpos[:], d.qvel[:] = self.clip(d.qpos, d.qvel)
            q, v, warm = d.qpos, d.qvel, d.qacc_warmstart
            pairs = [[self.shape_ids[g] for g in c.geom] for c in d.contact if c.dist <= 0]
            contacts.extend(pairs)
            if not result:
                result = event((self.bodies[i]["role"], self.bodies[j]["role"]) for i, j in pairs)
                distance = self.distance(d.qpos)
        step = state["step"]+1
        ended, truncated, reward, distance = self.outcome(step, result, state["distance"], distance)
        return dict(q=d.qpos.tolist(), v=d.qvel.tolist(), warm=d.qacc_warmstart.tolist(),
                    joint_impulses=cache.tolist(), step=step, distance=float(distance),
                    score=state["score"]+float(reward), terminated=bool(ended), truncated=bool(truncated),
                    event=result, reward=float(reward), contacts=contacts)


class FreeFlightLevel(ProjectedLevel):
    """Use source projection in free flight. Keep the coupled MuJoCo solve at contact.

    One selected model integrates each substep. A geometry-only contact query
    on the incoming pose chooses the branch, independent of reference traces.
    A coupled solve resets the sequential impulse history for the next free flight.
    """
    backend = "mujoco_cpu_free_flight"

    def __init__(self, level_id, *, scene=None):
        super().__init__(level_id, scene=scene)
        if self.joints:
            self.coupled = Level(level_id, scene=self.scene)
            self.limitations = self.coupled.limitations + [
                "Incoming physical contacts select coupled MuJoCo, clearing the sequential joint cache."]

    def _model_for_pose(self, q):
        data = mj.MjData(self.coupled.model)
        data.qpos[:] = q
        mj.mj_fwdPosition(self.coupled.model, data)
        return self.coupled.model if data.ncon else self.model
