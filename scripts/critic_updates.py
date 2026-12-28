"""One matched upstream NablaPO regression on each frozen diagnostic window, CPU only."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core import checkpoint, targets
from nablapo.core.schedules import policy_schedule
from nablapo.core.trainer import actor_optimizer, jax_setup
from nablapo.nets import actor

from playgrad.files import read, sha, write
from scripts.critic_direction import H, N, RUN, config, restore

SEED = 884041
ARMS = ("base", "full", "reward", "opposite", "random")


def regression(run):
    cfg = config(run).learner
    net = read(run/"policy_spec.json")["network"]
    spec = actor.ActorSpec(**dict(net, hidden=tuple(net["hidden"])))
    t, s = cfg.targets, cfg.schedule
    if t.windows!=1 or t.steps_early or t.mirror_loss or t.clip_to_range or cfg.actor.input_ema:
        raise ValueError("Expected single-window h4 regression")
    opt = actor_optimizer(cfg.optim, policy_schedule(s, t.lr, t.steps), eps=t.eps)
    apply = actor.make(spec)[0]
    update = targets.make_update(t,H,N,cfg.window.cot_clip,s.decay_steps,jnp.ones(1),
                                 apply,opt,s.decay_start)

    @jax.jit
    def regress(params, state, gradient_of_loss, hist, actions, it, key):
        buf = targets.init_buffer(t,H,N,4,0,1,state,it)
        outs = dict(hist=hist.astype(jnp.bfloat16),goal=jnp.empty((H,N,0),jnp.bfloat16),a_pi=actions[...,None])
        changed, _, loss, _ = update(params, buf, gradient_of_loss, outs, key)
        # The native MLP reads the critic's normalizer. Freeze it across comparisons.
        return dict(changed, obs_norm=params["obs_norm"]),loss

    return cfg,spec,opt,regress


def setup(run):
    cfg,spec,opt,regress = regression(run)

    def evaluate(path, update, data):
        arrays, meta = checkpoint.read(path)
        if meta["update"]!=update:
            raise ValueError("Unexpected learner update")
        params = restore(path,spec,cfg)[0]
        state = checkpoint.restore(arrays,"opt_targets",opt.init(params))
        device = "cot_clipped" in data
        # Standalone CPU smoke uses a centered difference of the unclipped objective.
        if device:
            total, reward = data["cot_clipped"],data["cot_reward"]
            actions = data["training_actor"]
        else:
            reward, _, total = data["fd"][0]
            actions = data["actor"]
        if total.shape!=(H,N) or data["hist"].shape!=(H,N,4):
            raise ValueError("Unexpected window dimensions")
        rng = np.random.default_rng(SEED)
        random = total*rng.choice(np.float32([-1,1]),total.shape)
        changes = dict(full=total,reward=reward,opposite=-total,random=random)
        actors = dict(base=params)
        stats = {}
        for name,g in changes.items():
            new, loss = regress(params,state,-g[...,None]/N,data["hist"],actions,jnp.int32(update),
                                jax.random.PRNGKey(SEED))
            actors[name] = new
            delta = jax.tree.map(lambda x,y:x-y,new["net"],params["net"])
            norm = float(np.sqrt(sum(np.square(v).sum() for v in jax.tree.leaves(delta))))
            stats[name] = dict(loss=float(loss), parameter_step_l2=norm)
        return actors, stats, device

    return evaluate


def run(folder, source, out, updates):
    jax_setup()
    evaluate = setup(folder)
    out.mkdir(parents=True,exist_ok=True)
    for u in updates:
        ck = folder/f"ckpt/full_{u:06d}.npz"
        path = source/f"direction_{u:06d}.npz"
        record = read(path.with_suffix(".json"))
        if sha(ck)!=record["checkpoint_sha256"] or sha(path)!=record["trace_sha256"]:
            raise ValueError("Diagnostic data does not match checkpoint")
        with np.load(path) as data:
            actors, stats, cuda = evaluate(ck,u,data)
        dest = out/f"updates_{u:06d}.npz"
        checkpoint.save(dest,actors,dict(update=u))
        arrays,_ = checkpoint.read(dest)
        if not all(np.isfinite(x).all() for x in arrays.values()):
            raise FloatingPointError("Non-finite actor")
        write(dest.with_suffix(".json"),dict(update=u,seed=SEED,steps=stats,
              gradient="cuda_clipped" if cuda else "cpu_unclipped_fd",sha256=sha(dest),
              checkpoint_sha256=sha(ck),trace_sha256=sha(path)))
        print(u,stats["full"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=RUN)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--updates",type=int,nargs="+",default=[256])
    a = p.parse_args()
    run(a.run,a.source,a.out,a.updates)
