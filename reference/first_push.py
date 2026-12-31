"""Why does a NablaPO run win from everywhere but the exact start? CPU, PlayGrad's MuJoCo version, no training. About 1 minute each.

JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m reference.first_push RUN push [1 or -1] [UPDATE,UPDATE...]
                                                                                     saved averaged policies, with the first 0, 1, 2, 4 or 8 commands of motor 0 forced
JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m reference.first_push RUN -1       a push to the left held for 8 decisions: is moving it to the right rated
                                                                                     better by the saved critic, on average over noise? Also -3, the training cap
The second form is for Swing-Up only. RUN is a run folder with arm.json, dense/ and, for the second form, snap/000610.npz.
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.levels import Level
from playgrad.observations import initial_contacts, make_observer
run,what=sys.argv[1:3]; L=Level(json.load(open(f"{run}/arm.json"))["scene"])
see=jax.jit(make_observer(L,"symbolic_flat"))
c=jnp.asarray(initial_contacts(L))
ob=lambda s: np.asarray(see(jnp.float32(s["q"]),jnp.float32(s["v"]),c),float)
def mlp(N,m,s2):
    def f(o):
        x=np.clip((o-m)/np.sqrt(s2+1e-8),-10,10)
        for w,b in N[:-1]: x=x@w+b; x=x/(1+np.exp(-np.clip(x,-700,700)))
        return x@N[-1][0]+N[-1][1]
    return f
if what=="push":
    push = float(sys.argv[3]) if len(sys.argv) > 3 else 1.
    for u in map(int, sys.argv[4].split(",")) if len(sys.argv) > 4 else (300, 600, 900, 1200):
        with np.load(f"{run}/dense/{u:06d}.npz") as z: act = mlp([(z[f"actor/['net'][{i}][0]"].astype(float),z[f"actor/['net'][{i}][1]"].astype(float)) for i in range(4)],*(z[f"actor/['obs_norm'][{i}]"].astype(float) for i in range(2)))
        out=[]; first=act(ob(L.reset()))[0]
        for n in (0,1,2,4,8):
            s=L.reset(); k=0
            while not(s["terminated"] or s["truncated"]):
                a=act(ob(s))
                if k<n: a=a.copy(); a[0]=push
                s=L.step(s,a); k+=1
            out.append(f"{n} forced: {'win' if s['event']==1 else 'no win'} ({k})")
        print("update",u,f"own first command {first:+.2f},",f"pushed {push:+.0f}:",out,flush=True)
else:
    with np.load(f"{run}/snap/000610.npz") as z:
        n=sum(k.startswith("critic/") for k in z.files)//2; V=mlp([(z[f"critic/[{i}][0]"].astype(float),z[f"critic/[{i}][1]"].astype(float)) for i in range(n)],z["cnorm/[0]"].astype(float),z["cnorm/[1]"].astype(float))
    def J(us):
        s=L.reset(); r=0
        for i,u in enumerate(us): s=L.step(s,[u,0,0,0,0,0]); r+=.99**i*s["reward"]
        return r+.99**8*float(V(ob(s))[0])
    mean=float(what); rng=np.random.default_rng(0); E=rng.standard_normal((200,8))
    for sg in (.2,.4,.8,1.,2.):
        lo,mid,hi=(np.array([J(np.clip(mean+d+sg*e,-1,1)) for e in E]) for d in (-.25,0,.25)); g=(hi-lo)/.5
        print(f"policy mean {mean:+.0f}, noise {sg}: average score {mid.mean():+.3f}, best of 200 {mid.max():+.3f}, change per unit to the right {g.mean():+.3f} (se {g.std()/200**.5:.3f})",flush=True)
