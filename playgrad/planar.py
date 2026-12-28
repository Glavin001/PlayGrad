"""Opt-in planar constraints on the shared MJCF free-motion step.

The engine computes unconstrained dynamics, including actuator forces, gravity
and Euler integration. A fixed-shape JAX pass applies coupled in-plane impulses
and their positional corrections once. Ordering follows Jax2D 1.0.1 engine.py
(Michael Matthews, MIT, notices/Jax2D.txt). The independent runtime stays in
its own environment. Only the three padded shape layouts need specialization.
"""
from itertools import combinations, product
from typing import NamedTuple
from xml.etree import ElementTree as ET

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from playgrad import planar_kernels as k
from playgrad.levels import Level, collision_groups
from playgrad.physics import event


class Layout(NamedTuple):
    body: k.RigidBody
    links: k.Joint
    params: k.SimParams
    groups: jax.Array
    pairs: tuple
    gravity: jax.Array


def rows(kind, records):
    return kind(*(np.asarray([r[f] for r in records], dtype=(
        bool if f in ('active', 'is_fixed_joint', 'motor_has_joint_limits') else
        np.int32 if f in ('a_index', 'b_index', 'collision_mode', 'n_vertices') else np.float32))
                  for f in kind._fields))


def layout(level):
    s, f = level.scene['env_state'], level.fixed
    if (f['solver_batch_size'] != 16 or not f['do_warm_starting']
            or f['num_solver_iterations'] != 10 or f['max_polygon_vertices'] != 4):
        raise ValueError("Unsupported planar solver configuration")
    p = f['num_polygons']
    circles = range(p, len(level.bodies))
    pairs = tuple(np.asarray(list(ids), np.int32) for ids in (
        ((a, b) for a, b in combinations(range(p), 2) if b >= f['num_static_fixated_polys']),
        product(circles, range(p)), combinations(circles, 2)))
    body, links = rows(k.RigidBody, level.bodies), rows(k.Joint, s['joint'])
    params = k.SimParams(*(np.float32(level.params[key]) for key in k.SimParams._fields))
    groups = np.asarray(collision_groups(level.bodies, level.joints), np.int32)
    return Layout(body, links, params, groups, pairs, np.asarray(s['gravity'], np.float32))


def take(x, i):
    return jax.tree.map(lambda a: a[i], x)


def velocity(body, a, b, delta):
    av, bv, aw, bw = delta[:4]
    return body._replace(velocity=body.velocity.at[a].add(av).at[b].add(bv),
                         angular_velocity=body.angular_velocity.at[a].add(aw).at[b].add(bw))


def schedule(active, offset):
    # Spread simultaneous contacts over the same sequence of 16-wide
    # batches as in the source. Use a dedicated no-op row for padding.
    n = active.shape[0]
    ids = jnp.argsort(active, stable=True) + offset
    return jnp.pad(ids, (0, -n % 16), constant_values=-1).reshape(16, -1).T


def manifolds(layout, body, prev):
    generators = (k.generate_manifolds_polygon_polygon,
                  k.generate_manifold_circle_polygon, k.generate_manifold_circle_circle)
    outputs, batches, pairs = [], [], []
    offset = 0
    for g, (fn, ids) in enumerate(zip(generators, layout.pairs, strict=True)):
        n = len(ids)
        a, b = ids.T
        count = 2*n if g == 0 else n
        history = prev[offset:offset+count]
        if g == 0:
            history = history.reshape(2, n, 2).transpose(1, 0, 2)
        # An inactive contact always stores zero impulses.
        cache = k.CollisionManifold(None, None, None, jnp.ones(history.shape[:-1], bool),
                                    history[..., 0], history[..., 1], None)
        result = jax.vmap(fn)(take(body, a), take(body, b), cache)
        if g == 0:
            order = schedule(jnp.any(result.active, axis=1), offset)
            batches.extend((order, jnp.where(order < 0, -1, order+n)))
            outputs.extend(take_axis(result, i) for i in range(2))
            pairs.extend((ids, ids))
        else:
            batches.append(schedule(result.active, offset))
            outputs.append(result)
            pairs.append(ids)
        offset += count
    return (jax.tree.map(lambda *x: jnp.concatenate(x), *outputs),
            jnp.concatenate(batches), jnp.concatenate(pairs))


def take_axis(record, i):
    return jax.tree.map(lambda a: a[:, i], record)


def joint_step(body, joint, params):
    a, b = joint.a_index, joint.b_index
    change = k.resolve_joint(take(body, a), take(body, b), joint, params)
    body = velocity(body, a, b, change)
    position = body.position.at[a].add(change[4]).at[b].add(change[5])
    return body._replace(position=position), joint._replace(acc_impulse=change[7], acc_r_impulse=change[8])


def solve(layout, pose, incoming, free, joint_cache, contact_cache):
    """Generalized coordinates in source slots, including immovable shapes."""
    p = layout.params
    body = layout.body._replace(position=pose[:, :2], rotation=pose[:, 2],
                                velocity=incoming[:, :2], angular_velocity=incoming[:, 2])
    # Restitution is measured after gravity but before external actuation.
    impact = incoming[:, :2] + (body.inverse_mass[:, None] != 0)*layout.gravity*p.dt
    contacts, batches, pairs = manifolds(layout, body._replace(velocity=impact), contact_cache)
    a, b = pairs.T
    allowed = layout.groups[a] != layout.groups[b]
    body = body._replace(velocity=free[:, :2], angular_velocity=free[:, 2])
    body = velocity(body, a, b, jax.vmap(k.resolve_warm_starting_impulse)(
        take(body, a), take(body, b), contacts, allowed))
    links = layout.links._replace(acc_impulse=joint_cache[:, :2], acc_r_impulse=joint_cache[:, 2])
    ja, jb = links.a_index, links.b_index
    body = velocity(body, ja, jb, jax.vmap(k.resolve_joint_warm_start)(
        take(body, ja), take(body, jb), links))

    def resolve(carry, indices):
        obj, normal, tangent = carry
        ia, ib = pairs[indices].T
        enabled = (indices >= 0) & allowed[indices]
        m = take(contacts, indices)._replace(acc_impulse_normal=normal[indices],
                                             acc_impulse_tangent=tangent[indices])
        change = jax.vmap(k.resolve_collision, in_axes=(0, 0, 0, 0, None))(
            take(obj, ia), take(obj, ib), m, enabled, p)
        # Discard padding updates, even when the last actual contact is live.
        out = jnp.where(indices < 0, len(pairs), indices)
        return (velocity(obj, ia, ib, change), normal.at[out].set(change[4], mode='drop'),
                tangent.at[out].set(change[5], mode='drop'))

    rr, cr, cc = layout.pairs
    clear_tail = jnp.concatenate([
        (jnp.arange(len(block)) == len(block)-1) & (len(block) % 16 != 0)
        for block in (rr, rr, cr, cc)])

    def sweep(_, carry):
        obj, joints, normal, tangent = carry
        obj, joints = jax.lax.scan(lambda x, y: joint_step(x, y, p), obj, joints)
        def batch(values, ids):
            active = jnp.any((ids >= 0) & contacts.active[ids] & allowed[ids])
            return jax.lax.cond(active, resolve, lambda c, _: c, values, ids), None
        (obj, normal, tangent), _ = jax.lax.scan(batch, (obj, normal, tangent), batches)
        # In the pinned CPU reference, padding index -1 aliases the final
        # pair. Its zero impulse is the last write in the final batch.
        # Reproduce the resulting cache deterministically, avoiding scatter
        # races between padding and a simultaneously active last pair.
        normal = jnp.where(clear_tail, 0., normal)
        tangent = jnp.where(clear_tail, 0., tangent)
        return obj, joints, normal, tangent

    body, links, normal, tangent = jax.lax.fori_loop(0, 10, sweep, (
        body, links, contacts.acc_impulse_normal, contacts.acc_impulse_tangent))
    speed = jnp.column_stack((body.velocity, body.angular_velocity))
    shift = jnp.column_stack((body.position-pose[:, :2], jnp.zeros(len(pose))))
    return (shift + (speed-free)*p.dt, speed,
            jnp.column_stack((links.acc_impulse, links.acc_r_impulse)),
            jnp.column_stack((normal, tangent)), contacts.active)


solve_cpu = jax.jit(solve)


class PlanarLevel(Level):
    backend = 'mujoco_cpu_planar'

    def _mjcf(self):
        root = ET.fromstring(super()._mjcf())
        for tag in ('contact', 'equality', 'tendon'):
            root.remove(root.find(tag))
        self.limitations = ['Each translational carrier adds 1e-8 mass.',
                            'JAX resolves planar constraints outside the engine.']
        return ET.tostring(root, encoding='unicode')

    def __init__(self, level_id, *, scene=None):
        super().__init__(level_id, scene=scene)
        self.layout = layout(self)
        self.device_layout = jax.device_put(self.layout)
        self.ids = np.array(list(self.slots), np.int32)
        rr, cr, cc = self.layout.pairs
        self.pairs = np.concatenate((rr, rr, cr, cc))
        a, b = self.pairs.T
        dynamic = self.layout.body.inverse_mass != 0
        self.physical = ((self.layout.groups[a] != self.layout.groups[b]) & (dynamic[a] | dynamic[b]))
        self.pose = np.column_stack((self.layout.body.position, self.layout.body.rotation))
        self.speed = np.column_stack((self.layout.body.velocity, self.layout.body.angular_velocity))

    def reset(self):
        links = self.layout.links
        return dict(super().reset(),
                    joint_impulses=np.column_stack((links.acc_impulse, links.acc_r_impulse)).tolist(),
                    contact_impulses=np.zeros((len(self.pairs), 2)).tolist())

    def step(self, state, action, *, on_substep=None):
        if state['terminated'] or state['truncated']:
            raise ValueError('reset after episode end')
        action = np.asarray(action, np.float32)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError('expected six finite controls')
        data = mujoco.MjData(self.model)
        data.qpos[:], data.qvel[:], data.qacc_warmstart[:] = state['q'], state['v'], state['warm']
        jc, cc = (np.asarray(state[key], np.float32) for key in ('joint_impulses', 'contact_impulses'))
        pose, incoming = self.pose.copy(), self.speed.copy()
        seen, result = [], 0
        for _ in range(self.fixed['frame_skip']):
            pose[self.ids] = data.qpos.reshape(-1, 3)
            incoming[self.ids] = data.qvel.reshape(-1, 3)
            data.ctrl[:] = self.controls(data.qpos, data.qvel, action)
            mujoco.mj_step(self.model, data)
            if any(w.number for w in data.warning):
                raise FloatingPointError('MuJoCo solver warning or implicit reset')
            free = incoming.copy()
            free[self.ids] = data.qvel.reshape(-1, 3)
            dq, speed, jc, cc, active = map(np.asarray, solve_cpu(self.device_layout, pose, incoming, free, jc, cc))
            q = data.qpos.astype(np.float32) + dq[self.ids].ravel()
            data.qpos[:], data.qvel[:] = self.clip(q, speed[self.ids].ravel())
            hits = self.pairs[active & self.physical].tolist()
            seen.extend(hits)
            if on_substep is not None:
                on_substep(data.qpos.copy(), data.qvel.copy(), hits)
            if not result:
                result = event((self.bodies[a]['role'], self.bodies[b]['role']) for a, b in self.pairs[active])
                distance = self.distance(data.qpos)
        step = state['step']+1
        ended, truncated, reward, distance = self.outcome(step, result, state['distance'], distance)
        return dict(q=data.qpos.tolist(), v=data.qvel.tolist(), warm=data.qacc_warmstart.tolist(),
                    joint_impulses=jc.tolist(), contact_impulses=cc.tolist(), step=step,
                    distance=float(distance), score=state['score']+float(reward), terminated=bool(ended),
                    truncated=bool(truncated), event=result, reward=float(reward), contacts=seen)
