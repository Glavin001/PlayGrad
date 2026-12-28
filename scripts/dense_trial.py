"""Uninterrupted H4 training, including initialization and all 256 learner snapshots."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch
from playgrad.files import read,write,sha
from scripts import native_trial
from scripts.dense_checkpoint import capture


def run(method,out,seed,updates=256):
    rate = method=="lr"
    if rate:
        method="nablapo"
    learn=native_trial.learn

    def settings(args):
        return learn([*args,"learner.targets.lr=0.0006"] if rate else args)

    if method=="ppo":
        with patch.dict(os.environ,PLAYGRAD_DENSE="1"):
            native_trial.run(method,out,seed=seed,updates=updates)
    else:
        with capture(out,updates,method),patch.object(native_trial,"learn",settings):
            native_trial.run(method,out,seed=seed,updates=updates,interval=1)
    values=read(out/"config.json")["values"]
    if rate and values["learner.targets.lr"]!=.0006:
        raise ValueError("Mismatched regression rate")
    files = [out/f"ckpt/full_{u:06d}.npz" for u in range(updates+1)]
    write(out/"dense.json",dict(method=method,seed=seed,targets_lr=values.get("learner.targets.lr"),
        updates=updates,decisions_per_update=256,files={p.name:sha(p) for p in files},
        actor_optimizer_steps_per_update={"nablapo":4,"ppo":16,"shac":1}[method],
        critic_optimizer_steps_per_update=16 if method=="ppo" else 4))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=("ppo","shac","nablapo","lr"))
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.method,a.out,a.seed)
