"""Kinetix native symbolic observations over the shared physical state.

Build once per scene, then jit or vmap the returned function over q, v and
last-substep contact masks. Graph edges and role IDs are discrete inputs.
"""
from collections import namedtuple
from functools import lru_cache
from itertools import combinations, product
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from .levels import collision_groups

MODES=("symbolic_flat","symbolic_flat_padded","symbolic_entity")


def get_pairwise_interaction_indices(fixed):
    # Jax2D 1.0.1 ordering. Manifold attention is directed.
    c,p=range(fixed.num_circles),range(fixed.num_polygons)
    groups=[list(combinations(c,2)), list(product(c,p)),
            [(a,b) for a,b in combinations(p,2) if b>=fixed.num_static_fixated_polys]]
    return (*map(len,groups),*(jnp.array(g,jnp.int32).reshape(-1,2) for g in groups))


@lru_cache(None)
def _record(names):
    return namedtuple("Fields",names)


def record(**fields):
    return _record(tuple(fields))(*fields.values())


def column(rows,key):
    values=[x[key] for x in rows]
    if key in ("active","is_fixed_joint","motor_on","motor_has_joint_limits"):
        dtype=jnp.bool_
    elif key in ("a_index","b_index","object_index","role","n_vertices","motor_binding","thruster_binding"):
        dtype=jnp.int32
    else:
        dtype=jnp.float32
    return jnp.asarray(values,dtype)


def _objects(rows, names):
    return record(**{key:column(rows,key) for key in names.split()})


def make_observer(level, mode="symbolic_entity"):
    """Return a forward renderer for one mode, or a dict of all fields for 'all'."""
    from ._kinetix_features import make_render_entities,make_render_symbolic
    if mode not in (*MODES,"all"):
        raise ValueError("Unknown symbolic mode. For Kinetix pixels use playgrad.kinetix_pixels.Camera")
    fixed=SimpleNamespace(**level.fixed)
    params=SimpleNamespace(**level.params)
    data=level.scene["env_state"]
    common="active position velocity rotation angular_velocity inverse_mass inverse_inertia friction restitution "
    polygon=_objects(data["polygon"],common+"vertices n_vertices")
    circle=_objects(data["circle"],common+"radius")
    joint=_objects(data["joint"],"active a_index b_index a_relative_pos b_relative_pos rotation "
                   "is_fixed_joint motor_speed motor_power motor_on motor_has_joint_limits min_rotation max_rotation")
    thruster=_objects(data["thruster"],"active object_index relative_position rotation power")
    groups=np.asarray(collision_groups(level.bodies,level.joints))
    mask=jnp.asarray(groups[:,None]!=groups[None,:])
    n=fixed.num_polygons
    slots=jnp.asarray(list(level.slots),jnp.int32)
    poses=jnp.concatenate((polygon.position,circle.position))
    angles=jnp.concatenate((polygon.rotation,circle.rotation))
    speed=jnp.concatenate((polygon.velocity,circle.velocity))
    spins=jnp.concatenate((polygon.angular_velocity,circle.angular_velocity))
    _,_,_,cc,cr,rr=get_pairwise_interaction_indices(fixed)
    cr=cr.at[:,0].add(n)
    cc=cc+n
    render_entity=make_render_entities(params,fixed)
    render_flat=make_render_symbolic(params,fixed)
    render_padded=make_render_symbolic(params,fixed,padded=True)
    constants=dict(joint=joint,thruster=thruster,gravity=jnp.float32(data["gravity"]),
                   polygon_densities=column(data["polygon"],"density"),polygon_shape_roles=column(data["polygon"],"role"),
                   circle_densities=column(data["circle"],"density"),circle_shape_roles=column(data["circle"],"role"),
                   motor_bindings=column(data["joint"],"motor_binding"),
                   thruster_bindings=column(data["thruster"],"thruster_binding"),collision_matrix=mask)

    def observe(q,v,pairs):
        if q.shape!=(level.model.nv,) or v.shape!=q.shape or pairs.shape!=mask.shape:
            raise ValueError("Wrong pose, velocity or contact mask dimensions")
        q,v=q.reshape(-1,3),v.reshape(-1,3)
        position=poses.at[slots].set(q[:,:2])
        rotation=angles.at[slots].set(q[:,2])
        velocity=speed.at[slots].set(v[:,:2])
        omega=spins.at[slots].set(v[:,2])
        def dynamic(body,s):
            return body._replace(position=position[s],rotation=rotation[s],
                                 velocity=velocity[s],angular_velocity=omega[s])
        def active(indices,double=False):
            valid=pairs[indices[:,0],indices[:,1]]
            return record(active=jnp.stack((valid,jnp.zeros_like(valid)),axis=1) if double else valid)
        state=record(**constants,polygon=dynamic(polygon,slice(None,n)),circle=dynamic(circle,slice(n,None)),
                     acc_rr_manifolds=active(rr,True),acc_cr_manifolds=active(cr),acc_cc_manifolds=active(cc))
        if mode=="symbolic_flat":
            return render_flat(state)
        if mode=="symbolic_flat_padded":
            return render_padded(state)
        entities=render_entity(state)
        if mode=="symbolic_entity":
            return entities
        return dict(symbolic_flat=render_flat(state),symbolic_flat_padded=render_padded(state),**entities._asdict())
    return observe


def initial_contacts(level):
    """Recreate the saved manifold layout, including Kinetix's adjacent RR entries."""
    data=level.scene["env_state"]
    matrix=np.zeros((len(level.bodies),len(level.bodies)),bool)
    n=level.fixed["num_polygons"]
    _,_,_,cc,cr,rr=get_pairwise_interaction_indices(SimpleNamespace(**level.fixed))
    for kind,indices in (("cc",cc+n),("cr",cr.at[:,0].add(n)),("rr",rr)):
        pairs=data.get(f"acc_{kind}_manifolds",[])
        if not pairs:
            continue
        for i,(a,b) in enumerate(np.asarray(indices)):
            matrix[a,b]=matrix[b,a]=pairs[i]["active"] or (kind=="rr" and pairs[i+1]["active"])
    return matrix


def observe_state(observer,state,mask):
    return observer(jnp.float32(state["q"]),jnp.float32(state["v"]),jnp.asarray(mask,bool))


def observed_step(level,state,action):
    """Also capture the last physical and observation-only overlaps for the next decision."""
    import mujoco as mj
    from .runtime import bindings
    frames=[]
    after=level.step(state,bindings(action),on_substep=lambda q,v,p:frames.append((q,p)))
    mask=np.zeros((len(level.bodies),len(level.bodies)),bool)
    for a,b in frames[-1][1]:
        mask[a,b]=mask[b,a]=True
    others=list(observation_pairs(level))
    if others:
        d=mj.MjData(level.model)
        d.qpos[:]=frames[-2][0] if len(frames)>1 else state["q"]
        mj.mj_fwdPosition(level.model,d)
        for ga,gb,a,b,mixed in others:
            distance=mj.mj_geomDistance(level.model,d,ga,gb,.1,None)
            if distance<0 or (mixed and distance==0):
                mask[a,b]=mask[b,a]=True
    return after,mask


def observation_pairs(level):
    """Manifolds exist before Jax2D filters constraints for impulse resolution.

    MuJoCo omits connected shapes and static pairs from the physical pair list.
    Query their geometry for attention masks only. The independent role-pair
    tests in overlaps.py decide scoring. Neither query adds impulses.
    """
    model = level.model
    physical = {tuple(sorted(pair)) for pair in zip(model.pair_geom1, model.pair_geom2, strict=True)}
    for a, b in combinations(range(model.ngeom), 2):
        if (a, b) in physical:
            continue
        i, j = level.shape_ids[a], level.shape_ids[b]
        if max(i, j) < level.fixed["num_static_fixated_polys"]:
            continue
        modes = (level.bodies[i]["collision_mode"], level.bodies[j]["collision_mode"])
        if 0 in modes and 2 not in modes:
            continue
        yield a, b, i, j, model.geom_type[a] != model.geom_type[b]


def export(task, mode, out, action=None):
    """Write one named NPZ observation without introducing a simulator dependency in the actor."""
    from .runtime import level
    sim=level(task)
    state=sim.reset()
    if action is not None:
        state,mask=observed_step(sim,state,action)
    else:
        mask=initial_contacts(sim)
    if mode=="pixels":
        from .kinetix_pixels import Camera
        from .pixels import Renderer
        # Retain the original 96-pixel pilot input under its existing key.
        # image and global_info implement the upstream PixelObservations API.
        fields=Camera(sim.scene).observation(state)
        with Renderer() as renderer:
            fields["pixels"]=renderer.frames(task,[state])[0]
        fields["timestamp_s"]=np.asarray(fields["timestamp_s"])
    else:
        if mode not in MODES:
            raise ValueError("Unsupported mode")
        value=observe_state(make_observer(sim,mode),state,mask)
        fields=value._asdict() if mode=="symbolic_entity" else {mode:value}
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("xb") as stream:
        np.savez_compressed(stream,**fields)
    return {k:v.shape for k,v in fields.items()}
