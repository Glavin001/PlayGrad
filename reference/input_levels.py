"""Rounding exposure of every authored Kinetix level, from random play in original Kinetix. One compile per size.

JAX_PLATFORMS=cpu PYTHONPATH=.:upstream/Kinetix .venv-kinetix/bin/python -m reference.input_levels l OUT.json   (sizes s, m, l)
"""
import sys,json,glob,time,numpy as np,jax,jax.numpy as jnp
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.util.saving import load_from_json_file
from playgrad.inputs import check
size,out=sys.argv[1],sys.argv[2]; fs=sorted(glob.glob(f"upstream/Kinetix/kinetix/levels/{size}/*.json")); fn={}; rows=[]
for f in fs:
    name=f.split("levels/")[1][:-5]; t=time.time()
    level,fixed,params=load_from_json_file(name); key=str((fixed,))
    if key not in fn:
        env=make_kinetix_env(ActionType.CONTINUOUS,ObservationType.SYMBOLIC_FLAT,None,params,fixed,auto_reset=False)
        def ep(level,params,k,env=env):
            o,s=env.reset(k,params,level)
            def body(c,kk):
                o,s,l=c; ka,kb=jax.random.split(kk); n=env.action_space(params).shape[0]
                q,t,r,d,_=env.step(kb,s,jax.random.uniform(ka,(n,),minval=-1,maxval=1),params); w=lambda x,y:jnp.where(l,x,y)
                return (w(q,o),jax.tree.map(w,t,s),l&~d),(o,l)
            return jax.lax.scan(body,(o,s,True),jax.random.split(k,128))[1]
        fn[key]=jax.jit(jax.vmap(ep,(None,None,0)))
    O,L=map(np.asarray,fn[key](level,params,jax.random.split(jax.random.PRNGKey(0),8))); x=O[L]
    rows.append(dict(level=name,states=len(x),seconds=round(time.time()-t,1),finite=bool(np.isfinite(x).all()),**check(x),centered=check(x-O[0,0])["ratio"])); r=rows[-1]
    print(name,len(x),r["inputs"],r["never_change"],r["never_change_and_rounded"],f"{r['ratio']:.3f}",r["seconds"],flush=True); json.dump(rows,open(out,"w"))
