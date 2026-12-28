"""Test frozen one-update actors with common draws in the original Kinetix runtime."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.files import read,sha,write
from reference.h4_critic import build, network, GAMMA, NOISE, HORIZON, RUN

ARMS = ("base","full","reward","opposite","random")
SEED = 884042


def load(path):
    if sha(path)!=read(path.with_suffix(".json"))["sha256"]:
        raise ValueError("Actor artifact mismatch")
    with np.load(path) as a:
        def pack(key):
            return np.stack([a[name+"/"+key] for name in ARMS])
        params = [(pack(f"['net'][{i}][0]"),pack(f"['net'][{i}][1]")) for i in range(3)]
        norm = (pack("['obs_norm'][0]"),pack("['obs_norm'][1]"))
        if not all((x[0]==x).all() for x in norm):
            raise ValueError("Unmatched normalizer")
        return params,norm


def evaluator(sim):
    def single(params, norm, gap, tape):
        def turn(carry, z):
            state, ended, event, score, discounted, discount, steps = carry
            a = network(params,norm,sim.obs(state)) + NOISE*z
            nxt,r,e,done = sim.step(state,a)
            state = jax.tree.map(lambda p,q:jnp.where(ended,p,q),state,nxt)
            return (state, ended|done, jnp.where(ended,event,e), score+jnp.where(ended,0.,r),
                    discounted+jnp.where(ended,0.,discount*r), discount*GAMMA, steps+(~ended)), None
        init = (sim.reset(gap),jnp.bool_(False),jnp.float32(0),jnp.float32(0),
                jnp.float32(0),jnp.float32(1),jnp.int32(0))
        (_, ended, event, score, discounted, _, steps), _ = jax.lax.scan(turn,init,tape)
        return ended, event, score, discounted, steps

    return jax.jit(jax.vmap(jax.vmap(single,in_axes=(None,None,0,0)),in_axes=(0,0,None,None)))


def run(folder, source, updates):
    sim = build(folder,updates[0])
    evaluate = evaluator(sim)
    rng = np.random.default_rng(SEED)
    gaps = rng.uniform(.55,1.55,32).astype(np.float32)
    noise = rng.standard_normal((len(gaps),HORIZON)).astype(np.float32)
    summary = {}
    for u in updates:
        path = source/f"updates_{u:06d}.npz"
        if read(path.with_suffix(".json"))["checkpoint_sha256"]!=sha(folder/f"ckpt/full_{u:06d}.npz"):
            raise ValueError("Source checkpoint mismatch")
        params,norm=load(path)
        done,event,score,discounted,steps = jax.device_get(evaluate(params,norm,gaps,noise))
        if not done.all() or not np.isfinite(discounted).all() or not np.all((event!=0)|(steps==HORIZON)):
            raise ValueError("Incomplete native episodes")
        dest = source/f"native_{u:06d}.npz"
        np.savez_compressed(dest,gaps=gaps,noise=noise,event=event,score=score,
                            discounted=discounted,steps=steps,arms=ARMS)
        rows = {}
        for i,name in enumerate(ARMS):
            rows[name]=dict(wins=int((event[i]==1).sum()),hazards=int((event[i]==-1).sum()),
                            timeouts=int((event[i]==0).sum()),mean_score=float(score[i].mean()),
                            discounted=float(discounted[i].mean()),
                            better_vs_full=int((discounted[i]-discounted[1]>1e-6).sum()),
                            worse_vs_full=int((discounted[i]-discounted[1]<-1e-6).sum()))
        summary[str(u)]=dict(arms=rows,source=sha(path),native=sha(dest))
        print(u,[(k,v["wins"],round(v["discounted"],4)) for k,v in rows.items()],flush=True)
    write(source/"native.json",dict(seed=SEED,starts=len(gaps),gamma=GAMMA,noise=NOISE,results=summary))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=RUN)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--updates",type=int,nargs="+",default=[256])
    a = p.parse_args()
    run(a.run,a.source,a.updates)
