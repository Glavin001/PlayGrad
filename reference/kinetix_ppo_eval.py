"""Score the independent upstream PPO checkpoints with Kinetix's evaluator."""
from pathlib import Path
import hashlib
import json
import sys
import time
import jax
import numpy as np
import optax
from flax.serialization import msgpack_restore, to_state_dict
from flax.training.train_state import TrainState
from hydra import initialize_config_dir, compose
from omegaconf import OmegaConf
from kinetix.models import make_network_from_config
from kinetix.util import generate_params_from_config, make_eval_fn, normalise_config
from kinetix.util.eval_utils import EvalSpec
from kinetix.util.train_utils import make_env

from reference.original import load_evaluation_levels


def main(root):
    names = ["s/h4_thrust_aim"]
    levels, static = load_evaluation_levels(names)
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        cfg = compose("ppo", overrides=["env_size=s","eval=eval_all","misc.use_wandb=false"])
    config = normalise_config(OmegaConf.to_container(cfg),"PPO",save_config=False)
    params,_ = generate_params_from_config(config)
    config["static_env_params"] = to_state_dict(static)
    env = make_env(config,static,params)
    net = make_network_from_config(env,params,config)
    spec = EvalSpec(levels_to_eval_on=levels,number_of_levels=1,level_names=names,plot_videos=False)
    evaluate = make_eval_fn(env,params,20)
    record = dict(level=names[0], attempts=20, evaluation_seed=1,
                  dense_reward_scale=params.dense_reward_scale, steps=params.max_timesteps, checkpoints=[])
    metrics = [json.loads(line) for line in (root/"metrics.jsonl").read_text().splitlines()]
    expected = {0: json.loads((root/"initial.json").read_text())["initial"],
                **{m["update"]:m["checkpoint"] for m in metrics if "checkpoint" in m}}
    for i,digest in expected.items():
        data = (root/f"model-{i}.msgpack").read_bytes()
        assert hashlib.sha256(data).hexdigest()==digest
        state = TrainState.create(apply_fn=net.apply, params=msgpack_restore(data), tx=optax.identity())
        start=time.monotonic()
        score = evaluate(jax.random.PRNGKey(1),state,{"hand_designed":spec})["hand_designed"].episode_metrics
        outcome = {k:float(np.asarray(getattr(score,k))[0]) for k in
                   ("episode_solve_rates","episode_returns","episode_lengths")}
        outcome.update(update=i,sha256=digest,decisions=i*2048,eval_s=time.monotonic()-start,
                       train_s=metrics[i-1]["elapsed"] if i else 0.)
        record["checkpoints"].append(outcome)
        print(outcome,flush=True)
        (root/"evaluation.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
