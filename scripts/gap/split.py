"""Where does the action gap come from: error on constant or on varying inputs? Used channels, on-policy states."""
import sys,numpy as np,jax,jax.numpy as jnp
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.util.saving import load_from_json_file
import os; S=os.environ["GAP_DATA"]+"/"
scene,used=sys.argv[1],jnp.array([int(c) for c in sys.argv[2]]); z=np.load(S+"used_all.npz")
keys=sorted({"|".join(k.split("|")[:2]) for k in z.files if k.startswith(scene.split("/")[1])},key=lambda k:(k.split("|")[0],int(k.split("|")[1])))
P=lambda k: dict(net=[tuple(jnp.float32(z[f"{k}|live/['net'][{i}][{j}]"]) for j in range(2)) for i in range(4)],norm=tuple(jnp.float32(z[f"{k}|live/['obs_norm'][{i}]"]) for i in range(2)))
nz=lambda p,o: jnp.clip((o-p["norm"][0])/jnp.sqrt(p["norm"][1]+1e-8),-10,10)
def g(p,x):
    for w,b in p["net"][:-1]: x=jax.nn.silu(x@w+b)
    return x@p["net"][-1][0]+p["net"][-1][1]
level,fixed,params=load_from_json_file(scene)
env=make_kinetix_env(ActionType.CONTINUOUS,ObservationType.SYMBOLIC_FLAT,None,params,fixed,auto_reset=False); K=jax.random.PRNGKey(1); o0,s0=env.reset(K,params,level)
def ep(p,k):
    def body(c,kk):
        o,s,l=c; a=jnp.clip(g(p,nz(p,o)),-1,1)+.2*jax.random.normal(kk,(6,))
        n,t,r,d,_=env.step(K,s,a,params); w=lambda x,y:jnp.where(l,x,y)
        return (w(n,o),jax.tree.map(w,t,s),l&~d),(o,l)
    return jax.lax.scan(body,(o0,s0,True),jax.random.split(k,params.max_timesteps))[1]
ps=jax.tree.map(lambda *x:jnp.stack(x),*[P(k) for k in keys])
O,L=map(np.asarray,jax.jit(jax.vmap(jax.vmap(ep,(None,0)),(0,None)))(ps,jax.random.split(jax.random.PRNGKey(5),4)))
allo=O[L]; con=np.ptp(allo,0)==0; print(scene,"constant",con.sum(),"varying",(~con).sum())
np.savez(S+f"onpol_{scene.split('/')[1]}.npz",**{k:O[i][L[i]] for i,k in enumerate(keys)},con=con)
r=lambda x: float(np.sqrt(np.mean(np.asarray(x)[:,used]**2)))
for i,k in enumerate(keys):
    p=P(k); o=jnp.float32(O[i][L[i]]); x=nz(p,o); y=nz(p,jax.lax.reduce_precision(o,8,7)); E=np.asarray(y-x); a=g(p,x); m=jnp.array(con)
    print(f"{k:36s} |E| const {np.sqrt((E[:,con]**2).sum(1)).mean():5.1f} varying {np.sqrt((E[:,~con]**2).sum(1)).mean():.2f} | gap all {r(g(p,y)-a):6.3f} const only {r(g(p,jnp.where(m,y,x))-a):6.3f} varying only {r(g(p,jnp.where(m,x,y))-a):6.3f} | action spread {float(np.std(np.asarray(a)[:,used],0).mean()):.2f}",flush=True)
