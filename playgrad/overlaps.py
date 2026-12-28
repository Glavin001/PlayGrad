"""Kinetix scoring masks for pairs missing from the physical impulse table.

Jax2D 1.0.1 checks geometric overlap before filtering joint-connected or
immovable pairs in resolve_collision. These tests only supply hard role events.
They never add forces, modify poses, or choose a gradient through a contact.
"""
import numpy as np


def score_pairs(level):
    model=level.model
    physical={tuple(sorted((level.shape_ids[x],level.shape_ids[y])))
              for x,y in zip(model.pair_geom1,model.pair_geom2,strict=True)}
    static=level.fixed.get("num_static_fixated_polys",0)
    rows=[]
    for a in level.active:
        for b in level.active:
            i,j=a["id"],b["id"]
            product=a["role"]*b["role"]
            if i>=j or j<static or product not in (2,3) or (i,j) in physical:
                continue
            modes=(a["collision_mode"],b["collision_mode"])
            if 2 in modes or 0 not in modes:
                rows.append((i,j,product))
    return tuple(rows)


def touching(level, q, i, j, xp=np):
    """Pose(s) entering this substep. Convex polygons precede circles by slot."""
    def pose(k):
        if k in level.slots:
            start=3*level.slots[k]
            return q[...,start:start+3]
        body=level.bodies[k]
        data=xp.asarray([*body["position"],body["rotation"]],q.dtype)
        return xp.broadcast_to(data,(*q.shape[:-1],3))

    def polygon(body,transform):
        vertices=xp.asarray(body["vertices"][:body["n_vertices"]],q.dtype)
        c=xp.cos(transform[...,2:3])
        s=xp.sin(transform[...,2:3])
        x,y=vertices[:,0],vertices[:,1]
        return xp.stack((x*c-y*s,x*s+y*c),axis=-1)+transform[...,None,:2]

    def edges(poly):
        return xp.roll(poly,-1,axis=-2)-poly

    def squared(vec):
        return xp.sum(vec*vec,axis=-1)

    a,b=level.bodies[i],level.bodies[j]
    pa,pb=pose(i),pose(j)
    first_circle=level.fixed["num_polygons"]
    if i>=first_circle:
        return squared(pa[...,:2]-pb[...,:2]) < (a["radius"]+b["radius"])**2

    left=polygon(a,pa)
    if j>=first_circle:
        delta=pb[...,None,:2]-left
        lines=edges(left)
        side=lines[...,0]*delta[...,1]-lines[...,1]*delta[...,0]
        inside=xp.all(side>=0,axis=-1)|xp.all(side<=0,axis=-1)
        at=xp.clip(xp.sum(delta*lines,axis=-1)/squared(lines),0,1)
        nearest=squared(delta-at[...,None]*lines)
        return inside | (xp.min(nearest,axis=-1)<=b["radius"]**2)

    right=polygon(b,pb)
    lines=xp.concatenate((edges(left),edges(right)),axis=-2)
    axes=xp.stack((-lines[...,1],lines[...,0]),axis=-2)
    left_axes=left@axes
    right_axes=right@axes
    shared=(xp.min(left_axes,axis=-2)<xp.max(right_axes,axis=-2)) & (
            xp.min(right_axes,axis=-2)<xp.max(left_axes,axis=-2))
    return xp.all(shared,axis=-1)


def include(level, q, event, xp=np):
    for i,j,product in level.score_pairs:
        hit=touching(level,q,i,j,xp)
        if product==3:
            event=xp.where(hit,-1,event)
        else:
            event=xp.where(hit & (event==0),1,event)
    return event
