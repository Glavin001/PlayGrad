"""How often does random trying win a level, and does it matter how long each random command is held? PlayGrad's MuJoCo version, CPU, no training.

python -m reference.random_tries LEVEL RUN|none HOLD GAMES        (environment .venv, JAX_PLATFORMS=cpu PYTHONPATH=.)
none: random commands only. RUN: its newest policy at update 600, held to the motor's range, with random commands in half of the stretches of HOLD decisions.
"""
import sys

import numpy as np, jax, jax.numpy as jnp
from playgrad.levels import Level
from playgrad.observations import initial_contacts, make_observer
scene,run,hold,N=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); L=Level(scene); rng=np.random.default_rng(5)
if run!="none":
    see=jax.jit(make_observer(L,"symbolic_flat")); con=jnp.asarray(initial_contacts(L))
    with np.load(run+"/dense/000600.npz") as z:
        n=sum(k.startswith("live/['net']") for k in z.files)//2; net=[(z[f"live/['net'][{i}][0]"],z[f"live/['net'][{i}][1]"]) for i in range(n)]; m,v=z["live/['obs_norm'][0]"],z["live/['obs_norm'][1]"]
    def pol(s):
        x=np.clip((np.asarray(see(jnp.float32(s["q"]),jnp.float32(s["v"]),con))-m)/np.sqrt(v+1e-8),-10,10)
        for w,b in net[:-1]: x=x@w+b; x=x/(1+np.exp(-x))
        return x@net[-1][0]+net[-1][1]
wins=0; bad=0
for g in range(N):
    s=L.reset(); k=0
    while not(s["terminated"] or s["truncated"]):
        if k%hold==0: u=rng.uniform(-1,1,6); mine=rng.random()<.5
        # no policy: random commands only. With a policy: in half of the stretches a random command replaces it
        s=L.step(s,u if run=="none" or mine else np.clip(pol(s),-1,1)); k+=1
    wins+=s["event"]==1; bad+=s["event"]!=1 and k<256
print(scene[2:],"no policy" if run=="none" else run[-2:]+" stuck policy, half the stretches random","| each random command held",hold,"| won",wins,"of",N,"| hazard",bad,flush=True)
