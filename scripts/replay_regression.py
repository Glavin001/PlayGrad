"""Reapply each recorded upstream target update on CPU, including its original Adam state and key."""
import argparse
from pathlib import Path

import jax
import numpy as np
from nablapo.core import checkpoint
from nablapo.core.trainer import jax_setup
from nablapo.nets import actor

from playgrad.files import read,sha,write
from scripts.critic_updates import regression


def decompose(old, new, inputs, apply):
    # Sequential decomposition with a symmetric split of the interaction term.
    original = apply(old, inputs)
    both = apply(new, inputs)
    weight_only = apply(dict(old,net=new["net"]), inputs)
    norm_only = apply(dict(old,obs_norm=new["obs_norm"]), inputs)
    weight = .5*((weight_only-original)+(both-norm_only))
    norm = .5*((norm_only-original)+(both-weight_only))
    return dict(raw_mean=float(both.mean()),raw_delta=float((both-original).mean()),
                weights_delta=float(weight.mean()),normalization_delta=float(norm.mean()),
                saturated=int((abs(both)>=1.).sum()),mean_thrust=float((np.clip(both,-1.,1.)+1.).mean()/2))


def replay(run, out):
    jax_setup()
    _,spec,opt,regress = regression(run)
    apply = actor.make(spec)[0]
    predict = jax.jit(lambda p,x:apply(p,x,jax.numpy.empty((len(x),0))))
    template = actor.init(jax.random.PRNGKey(0),spec)
    opt_template = opt.init(template)
    init,_ = checkpoint.read(run/"ckpt/actor_000000.npz")
    source = checkpoint.restore(init,"actor",template)
    state = opt_template
    probes = read("reports/modal/native-nablapo-001/task/curve/native-curve.json")["stages"][0]["fresh"]["rows"]
    q = read("fixtures/h4-reset.json")["q"]
    inputs = np.float32([[r["gap"],q[1]-q[7],0,0] for r in probes])
    with np.load(run/"windows.npz") as t:
        tape = {k:t[k] for k in ("hist","grad_a","a_pi","key")}
    rows = []
    for i, entry in enumerate(read(run/"gradients.json")["rows"]):
        if entry["update"]!=i+1:
            raise ValueError("Missing update")
        actual,meta = checkpoint.read(run/f"ckpt/full_{i+1:06d}.npz")
        if meta["update"]!=i+1:
            raise ValueError("Mismatched update")
        predicted, loss = regress(source,state,tape["grad_a"][i],tape["hist"][i],
                                  tape["a_pi"][i,...,0],np.int32(i),tape["key"][i])
        target = checkpoint.restore(actual,"actor",template)
        deltas = jax.tree.leaves(jax.tree.map(lambda a,b:np.asarray(a)-b,predicted["net"],target["net"]))
        err = max(float(abs(x).max()) for x in deltas)
        rows.append(dict(update=i+1,max_weight_error=err,loss_error=abs(float(loss)-entry["regression_loss"]),
                         **decompose(source,target,inputs,predict)))
        source,state = target,checkpoint.restore(actual,"opt_targets",opt_template)
    write(out,dict(windows=sha(run/"windows.npz"),rows=rows,
                   max_weight_error=max(r["max_weight_error"] for r in rows),
                   max_loss_error=max(r["loss_error"] for r in rows)))
    print(len(rows),max(r["max_weight_error"] for r in rows),max(r["loss_error"] for r in rows))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    replay(args.run,args.out)
