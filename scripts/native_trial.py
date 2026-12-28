"""One uninterrupted native-reward h4 development pilot. No checkpoint chain."""
from dataclasses import replace
from pathlib import Path
import argparse
import json
import time

from nablapo.cli.train import main as learn
from nablapo.tasks import registry
from playgrad.files import read, write
from playgrad.gpu_task import Config, ThrustTask


def run(method, out, *, seed=92, updates=256, n=32, horizon=8, interval=32):
    if updates>256 or updates%interval or n*horizon>256:
        raise ValueError("Invalid pilot budget")
    start=time.monotonic()
    if ThrustTask.name not in registry.names():
        registry.register(ThrustTask.name,ThrustTask)
    if method=="ppo":
        from playgrad import ppo
        cfg=replace(ppo.options(),num_envs=n,horizon=horizon,updates=updates,
                    resume_at=updates//2,matched=True)
        task=ThrustTask(Config())
        ppo.train(task,task.build({"batch_sizes":(n,)}),seed,out,cfg)
        logs=read(out/"metrics.json")
        exposure=logs
    else:
        if method not in ("nablapo","shac"):
            raise ValueError(method)
        # Identical architecture, sampler and window. SHAC takes the direct actor gradient.
        learn(["configs/shac.toml" if method=="shac" else "configs/small.toml",
               "--out",str(out),"--set","task.family=playgrad_cuda","task.env=thrust",
               f"run.seed={seed}",f"run.updates={updates}","run.log_every=1",
               f"run.ckpt_every={interval}",f"run.full_ckpt_every={updates}",
               f"learner.num_envs={n}",f"learner.window.horizon={horizon}",
               "learner.window.max_episode_steps=256","learner.window.remat=true",
               "learner.window.cot_clip=3.0",f"learner.targets.batch={n*horizon}",
               f"learner.schedule.decay_steps={updates}"])
        logs=[json.loads(row) for row in (out/"log.jsonl").read_text().splitlines()]
        exposure=[entry["task"] for entry in logs]
    if len(logs)!=updates or logs[-1]["env_steps"]!=updates*n*horizon:
        raise RuntimeError("Missing final update")
    write(out/"trial.json",dict(method=method,objective="kinetix_native",seed=seed,
          decisions=updates*n*horizon,worlds=n,horizon=horizon,updates=updates,interval=interval,
          train_seconds=time.monotonic()-start, uninterrupted=True,
          observation="relative target pose and velocity",noise=.09,reset_pool="fixtures/variants.json",
          episodes_started=sum(len(r["starts"]) for r in exposure),
          early_decisions=sum(r["early_decisions"] for r in exposure),
          first_starts=exposure[0]["starts"],first_thrust=exposure[0]["thrust"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=["ppo","nablapo","shac"])
    p.add_argument("out",type=Path)
    args=p.parse_args()
    run(args.method,args.out)
