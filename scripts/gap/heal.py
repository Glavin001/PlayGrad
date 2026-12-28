"""Healthy fp32-trained policy + released regression with rounded copies, zero learning signal. Does the gap close?"""
import sys,numpy as np,jax,jax.numpy as jnp,optax
from scripts.mismatch_drift import forward,bf16
import os; S=os.environ["GAP_DATA"]+"/"
name,used=sys.argv[1],jnp.array([int(c) for c in sys.argv[2]]); z=np.load(S+"used_all.npz"); O=np.load(S+f"onpol_{name}.npz")
rms=lambda x: jnp.sqrt(jnp.mean(x[:,used]**2)); opt=optax.adam(6e-4,b1=.9,b2=.95); M=(1,10,30,100,200)
for s in (1,2,3):
    k=f"{name}-fp32-targets-s{s}|1000"; net=[tuple(jnp.float32(z[f"{k}|live/['net'][{i}][{j}]"]) for j in range(2)) for i in range(4)]; norm=tuple(jnp.float32(z[f"{k}|live/['obs_norm'][{i}]"]) for i in range(2))
    A=jnp.float32(O[k]); F=bf16(A); a0=forward(net,norm,A)
    for loss,ch in (("all six",jnp.arange(6)),("used only",used)):
        @jax.jit
        def up(c,key):
            net,st=c; t=jnp.clip(forward(net,norm,A),-1,1)
            def reg(c,kk):
                net,st=c; i=jax.random.randint(kk,(1024,),0,len(A)); g=jax.grad(lambda q:jnp.sum((forward(q,norm,F[i])-t[i])[:,ch]**2)/6/1024)(net); u,st=opt.update(g,st,net); return (optax.apply_updates(net,u),st),None
            (net,st),_=jax.lax.scan(reg,(net,st),jax.random.split(key,8)); b=forward(net,norm,A)
            return (net,st),jnp.array([rms(forward(net,norm,F)-b),jnp.mean(jnp.abs(b[:,used])>1),rms(jnp.clip(b,-1,1)-jnp.clip(a0,-1,1))])
        _,r=jax.lax.scan(up,(net,opt.init(net)),jax.random.split(jax.random.PRNGKey(s),200)); r=np.asarray(r)
        print(f"{name:17s} s{s} fit {loss:9s} states {len(A):4d} start gap {float(rms(forward(net,norm,F)-a0)):5.2f} | gap "+" ".join(f"{r[m-1,0]:.2f}" for m in M)+" | beyond limit "+" ".join(f"{r[m-1,1]:.2f}" for m in M)+" | drift "+" ".join(f"{r[m-1,2]:.2f}" for m in M),flush=True)
