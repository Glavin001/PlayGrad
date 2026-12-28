import sys,numpy as np,jax,jax.numpy as jnp
from scripts.mismatch_drift import forward,bf16
import os; S=os.environ["GAP_DATA"]+"/"; z=np.load(S+"used_all.npz")
for name,used,seeds in (("h4_cartpole",[0],range(1,6)),("mjc_half_cheetah",[0,1,2,3],(1,2,3))):
    O=np.load(S+f"onpol_{name}.npz")
    for s in seeds:
        out=[]
        for u in (1000,2000,4000):
            k=f"{name}-upstream-s{s}|{u}"; net=[tuple(jnp.float32(z[f"{k}|live/['net'][{i}][{j}]"]) for j in range(2)) for i in range(4)]; norm=tuple(jnp.float32(z[f"{k}|live/['obs_norm'][{i}]"]) for i in range(2))
            o=jnp.float32(O[k]); a=np.asarray(forward(net,norm,o))[:,used]; b=np.asarray(forward(net,norm,bf16(o)))[:,used]
            ex=lambda x: np.maximum(np.abs(x)-1,0)
            out.append(f"[{u}] beyond: real {(abs(a)>1).mean():.2f} seen {(abs(b)>1).mean():.2f}; mean overshoot real {ex(a).mean():.3f} seen {ex(b).mean():.3f}")
        print(name,s," ".join(out),flush=True)
