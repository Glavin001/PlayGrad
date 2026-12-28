"""Specialize the planar sweep to one fixed topology without changing the kernels.

Make once per PlanarLevel. As in planar.solve, differentiate the coordinates,
velocities and caches. The body slots, active flags, mobility, joint endpoints
and collision groups are structural and must match the level at construction.
"""

import jax
import jax.numpy as jnp
import numpy as np

from playgrad import planar_kernels as k
from playgrad.planar import manifolds, take


def batch_ids(active):
    """Invert the stable False-before-True order and the 16-row interleave."""
    n = len(active)
    if n <= 16:
        return jnp.zeros(n, jnp.int32)
    count = jnp.cumsum(active, dtype=jnp.int32)
    rank = jnp.where(active, n - count[-1] + count - 1, jnp.arange(n) - count)
    return rank % ((n + 15) // 16)


def _endpoints(nodes, ids):
    # Static stacks in the sweep. Each endpoint carries its current position,
    # which can change during every joint pass, even before the first contact.
    return jax.tree.map(lambda *xs: jnp.stack(xs), *(nodes[i] for i in ids))


def _add(node, dv, dw, dp=0.0):
    return node._replace(
        position=node.position + dp,
        velocity=node.velocity + dv,
        angular_velocity=node.angular_velocity + dw,
    )


def _apply(nodes, ids, delta, moving):
    # All collision impulses in a batch see the same incoming velocities.
    # Reduce them in source order, A endpoints first and then B endpoints.
    for side in (0, 1):
        for lane, slot in enumerate(ids[:, side]):
            if moving[slot]:
                nodes[slot] = _add(nodes[slot], delta[side][lane], delta[side + 2][lane])


def make_solver(level):
    layout = level.layout
    moving = (layout.body.inverse_mass != 0) | (layout.body.inverse_inertia != 0)
    count = len(moving)
    joints = list(zip(layout.links.a_index.tolist(), layout.links.b_index.tolist(), strict=True))
    rr, cr, cc = layout.pairs
    groups = []
    offset = 0
    for ids in (rr, rr, cr, cc):
        n = len(ids)
        a, b = ids.T
        allowed = layout.groups[a] != layout.groups[b]
        eligible = allowed & (moving[a] | moving[b]) & layout.body.active[a] & layout.body.active[b]
        valid = np.flatnonzero(eligible)
        groups.append((offset, n, allowed, valid, ids[valid]))
        offset += n
    movable = np.flatnonzero(moving).tolist()
    usable = np.flatnonzero(layout.links.active).tolist()
    collision = jax.vmap(k.resolve_collision, in_axes=(0, 0, 0, 0, None))

    def solve(layout, pose, incoming, free, joint_cache, contact_cache):
        p = layout.params
        impact = incoming[:, :2] + (layout.body.inverse_mass[:, None] != 0) * layout.gravity * p.dt
        body = layout.body._replace(
            position=pose[:, :2],
            rotation=pose[:, 2],
            velocity=impact,
            angular_velocity=incoming[:, 2],
        )
        # Use all slots for detection and native scoring. Only the original
        # dynamic schedule is dead here, so XLA can drop the unused sorts.
        contacts, _, _ = manifolds(layout, body, contact_cache)
        body = body._replace(velocity=free[:, :2], angular_velocity=free[:, 2])
        nodes = [take(body, i) for i in range(count)]
        links = layout.links._replace(
            acc_impulse=joint_cache[:, :2], acc_r_impulse=joint_cache[:, 2]
        )
        disabled = ~np.asarray(level.physical)
        warm = jax.vmap(k.resolve_warm_starting_impulse)(
            take(body, level.pairs[:, 0]),
            take(body, level.pairs[:, 1]),
            contacts,
            jnp.asarray(~disabled),
        )
        _apply(nodes, level.pairs, warm, moving)
        # The joint warm-start kernel reads rotation and inertial parameters only.
        warm = jax.vmap(k.resolve_joint_warm_start)(
            take(body, links.a_index), take(body, links.b_index), links
        )
        _apply(nodes, np.asarray(joints), warm, moving)

        shared = batch_ids(contacts.active[: len(rr)] | contacts.active[len(rr) : 2 * len(rr)])
        programs = []
        caches = []
        outside = []
        for offset, n, allowed, valid, ids in groups:
            section = slice(offset, offset + n)
            active = contacts.active[section]
            order = shared if offset < 2 * len(rr) else batch_ids(active)
            # Skipped batches leave their caches untouched. Any batch with an
            # allowed hit writes zeros to its disabled lanes. Padding also
            # clears the block's last entry at the end of each sweep.
            writes = jnp.zeros(n, bool)
            masks = []
            for group in range((n + 15) // 16):
                selected = order == group
                writes = writes | (selected & jnp.any(selected & active & allowed))
                masks.append(selected[valid])
            tail = (np.arange(n) == n - 1) & (n % 16 != 0)
            initial = jnp.stack(
                (contacts.acc_impulse_normal[section], contacts.acc_impulse_tangent[section]),
                axis=-1,
            )
            outside.append(jnp.where((writes | tail)[:, None], 0.0, initial))
            if len(valid):
                programs.append(
                    (ids, take(contacts, offset + valid), masks, tail[valid], offset + valid)
                )
                caches.append(initial[valid])

        def state(nodes):
            return tuple(
                (nodes[i].position, nodes[i].velocity, nodes[i].angular_velocity) for i in movable
            )

        def restore(values):
            slots = list(nodes)
            for i, (pos, v, w) in zip(movable, values, strict=True):
                slots[i] = slots[i]._replace(position=pos, velocity=v, angular_velocity=w)
            return slots

        joint_specs = [take(links, i) for i in usable]

        def sweep(_, carry):
            values, acc, cache = carry
            slots = restore(values)
            joint_out = []
            for i, link, (lin, ang) in zip(usable, joint_specs, acc, strict=True):
                a, b = joints[i]
                delta = k.resolve_joint(
                    slots[a], slots[b], link._replace(acc_impulse=lin, acc_r_impulse=ang), p
                )
                slots[a] = _add(slots[a], delta[0], delta[2], delta[4])
                slots[b] = _add(slots[b], delta[1], delta[3], delta[5])
                joint_out.append((delta[7], delta[8]))

            updated = []
            for (ids, m, masks, tail, _), current in zip(programs, cache, strict=True):
                for enabled in masks:
                    manifold = m._replace(
                        acc_impulse_normal=current[:, 0], acc_impulse_tangent=current[:, 1]
                    )
                    delta = collision(
                        _endpoints(slots, ids[:, 0]),
                        _endpoints(slots, ids[:, 1]),
                        manifold,
                        enabled,
                        p,
                    )
                    _apply(slots, ids, delta, moving)
                    new = jnp.stack(delta[4:6], axis=-1)
                    current = jnp.where(enabled[:, None], new, current)
                updated.append(jnp.where(tail[:, None], 0.0, current))
            return state(slots), tuple(joint_out), tuple(updated)

        acc = tuple((link.acc_impulse, link.acc_r_impulse) for link in joint_specs)
        values, acc, caches = jax.lax.fori_loop(0, 10, sweep, (state(nodes), acc, tuple(caches)))
        final = restore(values)
        speed = jnp.stack([jnp.concatenate((x.velocity, x.angular_velocity[None])) for x in final])
        shift = jnp.column_stack(
            (jnp.stack([x.position for x in final]) - pose[:, :2], jnp.zeros(len(pose)))
        )
        jc = [jnp.zeros(3, pose.dtype)] * len(joints)
        for i, (lin, ang) in zip(usable, acc, strict=True):
            jc[i] = jnp.concatenate((lin, ang[None]))
        output = jnp.concatenate(outside)
        if programs:
            output = output.at[np.concatenate([block[-1] for block in programs])].set(
                jnp.concatenate(caches)
            )
        return shift + (speed - free) * p.dt, speed, jnp.stack(jc), output, contacts.active

    return solve
