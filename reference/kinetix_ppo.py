"""Bounded H4 development run with Kinetix's original PPO training function."""
import hashlib
import argparse
import json
import time
import resource
from pathlib import Path

start=time.monotonic()
import jax
import numpy as np
from flax.serialization import to_bytes
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from experiments import ppo

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dense",type=Path,metavar="NEW_DIR",
                    help="Save the policy and RunnerState after each upstream rollout update")
args=parser.parse_args()
out=args.dense or Path("/work/runs/original-ppo")
out.mkdir(parents=True,exist_ok=False)
with initialize_config_dir(config_dir=str(Path("configs").resolve()),version_base=None):
    raw=compose(config_name="ppo",overrides=[
        "train_levels=s",'train_levels.train_levels_list=["s/h4_thrust_aim.json"]',
        "misc.use_wandb=false","misc.save_policy=false","learning.num_train_envs=32",
        "learning.num_minibatches=4","learning.total_timesteps=65536",
    ])
cfg=ppo.normalise_config(OmegaConf.to_container(raw),"PPO",save_config=not args.dense)
env,static=ppo.generate_params_from_config(cfg)
cfg["env_params"]=ppo.to_state_dict(env)
cfg["static_env_params"]=ppo.to_state_dict(static)
(out/"config.json").write_text(json.dumps(cfg,default=str,indent=2))
print("Building", cfg["action_type"],cfg["observation_type"],flush=True)
_,key=jax.random.split(jax.random.PRNGKey(cfg["seed"]))
train=ppo.make_train(cfg,env,static,return_update_step_and_init_state=True)
update,state=train(key)
jax.block_until_ready(state)
print("Initialized",time.monotonic()-start,flush=True)
def save(i):
    data=to_bytes(state.train_state.params)
    (out/f"model-{i}.msgpack").write_bytes(data)
    if args.dense:
        from kinetix_ppo_state import record
        record(state,out,i)
    return hashlib.sha256(data).hexdigest()
info=dict(source=hashlib.sha256(Path(ppo.__file__).read_bytes()).hexdigest(),
          seed=cfg["seed"],envs=32,steps=64,initial=save(0),
          parameters=sum(x.size for x in jax.tree.leaves(state.train_state.params)),
          init_seconds=time.monotonic()-start)
(out/"initial.json").write_text(json.dumps(info,indent=2))
for i in range(1,cfg["num_updates"]+1):
    before=time.monotonic()
    state,metrics=jax.block_until_ready(update(state,None))
    row=dict(update=i,decisions=i*2048,update_seconds=time.monotonic()-before,
             elapsed=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             completed_episode_means={k:float(v) if np.isfinite(v) else None for k,v in metrics.items()})
    if args.dense or i in (1,8,16,24,32):
        row["checkpoint"]=save(i)
    print(row,flush=True)
    with (out/"metrics.jsonl").open("a") as stream:
        print(json.dumps(row,allow_nan=False),file=stream)
    if not args.dense and row["elapsed"]>505:
        break
