"""Matched H4 PPO. Use python -m playgrad.ppo SEED OUT inside a bounded GPU worker.
The worker scores both methods with scripts/closed_eval.py after training.

The normal likelihood is for the sampled command before ThrustControl clips it.
This preserves the same fixed exploration as the matched ∇PO control. Its entropy
is constant unless learn_sigma is explicitly enabled for a separate experiment.
"""

import argparse
import math
import os
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from nablapo.core import checkpoint
from nablapo.core.critic import init_norm, normalize, update_norm
from nablapo.core.tree import tree_where
from nablapo.nets import actor, critic
from nablapo.policy.spec import write_spec

from playgrad.files import sha, write
from playgrad.gpu_task import Config, ThrustTask


@dataclass(frozen=True)
class Options:
    num_envs: int
    horizon: int
    updates: int
    resume_at: int
    epochs: int
    minibatches: int
    gamma: float
    lam: float
    clip: float
    lr: float
    grad_clip: float
    value_coef: float
    sigma: float
    learn_sigma: bool
    entropy_coef: float
    matched: bool = False

    def __post_init__(self):
        if not 0 < self.resume_at < self.updates:
            raise ValueError("Need updates both before and after resume")
        if (
            min(self.epochs, self.horizon, self.num_envs, self.minibatches) < 1
            or self.num_envs * self.horizon % self.minibatches
        ):
            raise ValueError("Uneven or empty minibatches")
        if not (
            0 <= self.gamma <= 1
            and 0 <= self.lam <= 1
            and 0 < self.clip < 1
            and self.sigma > 0
            and self.lr > 0
            and self.grad_clip > 0
        ):
            raise ValueError("Invalid PPO options")


def options(path="configs/ppo.toml"):
    return Options(**tomllib.loads(Path(path).read_text()))


SPEC = actor.ActorSpec("mlp", 4, 0, 1, hidden=(32, 32), activation="silu", init="he", input_norm=True)
policy, _, _ = actor.make(SPEC)
value_fn = critic.make(activation="silu")


def gae(reward, value, next_value, terminated, truncated, gamma, lam):
    """Time-major GAE. A timeout bootstraps from its final observation but cuts the trace."""
    delta = reward + gamma * jnp.where(terminated, 0.0, next_value) - value

    def back(carry, inputs):
        residual, done = inputs
        a = residual + gamma * lam * jnp.where(done, 0.0, carry)
        return a, a

    _, adv = jax.lax.scan(back, jnp.zeros_like(value[0]), (delta, terminated | truncated), reverse=True)
    return adv, adv + value


def standardize(advantages):
    return (advantages - advantages.mean()) / jnp.sqrt(advantages.var() + 1e-8)


def clipped_loss(logp, old_logp, advantage, clip):
    ratio = jnp.exp(logp - jax.lax.stop_gradient(old_logp))
    bound = jnp.clip(ratio, 1 - clip, 1 + clip)
    return -jnp.minimum(ratio * advantage, bound * advantage).mean()


def gaussian(action, mean, log_sigma):
    logp = -0.5 * ((action - mean) * jnp.exp(-log_sigma)) ** 2 - log_sigma - 0.5 * math.log(2 * math.pi)
    entropy = log_sigma + 0.5 * math.log(2 * math.pi * math.e)
    return logp.sum(-1), entropy.sum()


def predictions(params, norm, x):
    mean = policy({"net": params["net"], "obs_norm": norm[:2]}, x, x[..., :0])
    value = value_fn(params["critic"], normalize(norm, x, 1e-8))
    return mean, value


def initial(env, seed, cfg, optimizer):
    # Mirror NablaPO's actor/critic keys and initial rotated reset pool.
    key, ka, kc = jax.random.split(jax.random.PRNGKey(seed), 3)
    key, kr = jax.random.split(jax.random.fold_in(key, 0))
    pool = env.batch_reset(jax.random.fold_in(kr, 5), cfg.num_envs)
    start = jax.random.randint(jax.random.split(kr)[0], (), 0, cfg.num_envs)
    state = jax.tree.map(lambda a: a[(jnp.arange(cfg.num_envs) + start) % cfg.num_envs], pool)
    params = {
        "net": actor.init(ka, SPEC)["net"],
        "critic": critic.init(kc, 4, SPEC.hidden, "he", out_scale=0.01),
        "log_sigma": jnp.array([math.log(cfg.sigma)]),
    }
    return {
        "params": params,
        "norm": init_norm(4),
        "optimizer": optimizer.init(params),
        "key": key,
        "state": state,
        **({"pool": pool} if cfg.matched else {}),
    }


def make_update(env, cfg, optimizer):
    n = cfg.num_envs * cfg.horizon

    def collect(state, key, params, norm, replacement):
        noise, reset = jax.random.split(key)
        if cfg.matched:
            noise = jax.random.fold_in(key, 7)
        obs = state.residual
        mean, value = predictions(params, norm, obs)
        action = mean + jnp.exp(params["log_sigma"]) * jax.random.normal(noise, mean.shape)
        logp, _ = gaussian(action, mean, params["log_sigma"])
        after = env.batch_step(state, action)
        reward, _ = jax.vmap(env.reward)(state, after, action)
        term, trunc = env.terminated(after), env.truncated(after)
        v2 = value_fn(params["critic"], normalize(norm, after.residual, 1e-8))
        row = {
            "obs": obs,
            "action": action,
            "mean": mean,
            "reset": state.scene.step == 0,
            "index": state.index,
            "age": state.scene.step,
            "event": after.scene.event,
            "native": after.scene.reward,
            "old_logp": logp,
            "reward": reward,
            "value": value,
            "next_value": v2,
            "terminated": term,
            "truncated": trunc,
        }
        fresh = replacement if cfg.matched else env.batch_reset(reset, cfg.num_envs)
        return tree_where(term | trunc, fresh, after), row

    def loss(params, norm, b):
        mean, value = predictions(params, norm, b["obs"])
        scale = params["log_sigma"]
        logp, entropy = gaussian(
            b["action"], mean, scale if cfg.learn_sigma else jax.lax.stop_gradient(scale)
        )
        policy_loss = clipped_loss(logp, b["old_logp"], b["adv"], cfg.clip)
        value_loss = 0.5 * jnp.square(value - b["target"]).mean()
        delta = logp - b["old_logp"]
        metrics = {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "approx_kl": jnp.mean(jnp.expm1(delta) - delta),
            "clip_fraction": jnp.mean(jnp.abs(jnp.expm1(delta)) > cfg.clip),
        }
        return policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy, metrics

    @jax.jit
    def update(run):
        params, norm = run["params"], run["norm"]
        key, rollout, shuffle = jax.random.split(run["key"], 3)
        replacement = None
        if cfg.matched:
            # Exactly the env sampler in NablaPO trainer.actor_step and sample_resets.
            draw, rollout = jax.random.split(rollout)
            offset = jax.random.randint(jax.random.split(draw)[0], (), 0, cfg.num_envs)
            replacement = jax.tree.map(lambda x: x[(jnp.arange(cfg.num_envs)+offset)%cfg.num_envs],run["pool"])
        state, rows = jax.lax.scan(
            lambda s, k: collect(s, k, params, norm, replacement), run["state"], jax.random.split(rollout, cfg.horizon)
        )
        adv, target = gae(
            rows["reward"],
            rows["value"],
            rows["next_value"],
            rows["terminated"],
            rows["truncated"],
            cfg.gamma,
            cfg.lam,
        )
        rows.update(adv=standardize(adv), target=target)
        # The only differentiated function below is loss. The old policy, value targets,
        # observation moments, actions and entire simulator trajectory stay fixed.
        batch = jax.tree.map(lambda x: jax.lax.stop_gradient(x.reshape((n,) + x.shape[2:])), rows)
        indices = jax.vmap(lambda k: jax.random.permutation(k, n))(jax.random.split(shuffle, cfg.epochs))

        def minibatch(carry, idx):
            p, opt = carry
            data = jax.tree.map(lambda x: x[idx], batch)
            (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(p, norm, data)
            metrics["actor_grad_norm"] = optax.tree.norm(grads["net"])
            delta, opt = optimizer.update(grads, opt, p)
            return (optax.apply_updates(p, delta), opt), metrics

        (new, opt), logs = jax.lax.scan(
            minibatch, (params, run["optimizer"]), indices.reshape(-1, n // cfg.minibatches)
        )
        prior = norm
        norm = update_norm(norm, batch["obs"], 0.0, "count")
        # Frozen, training-pool starts, distinct from held-out evaluations.
        from playgrad.gpu_task import features
        starts = features(env.variants.q, env.variants.v)
        fresh, vf = predictions(new, norm, starts)
        before_norm, _ = predictions(new, prior, starts)
        log = jax.tree.map(jnp.mean, logs)
        change = jax.tree.map(jnp.subtract, new["net"], params["net"])
        log.update(
            actor_change=optax.tree.norm(change),
            reward=batch["reward"].mean(),
            native_mean=batch["native"].mean(),
            success=(batch["event"]==1).sum(),
            hazard=(batch["event"]==-1).sum(),
            fresh_observations=batch["reset"].sum(),
            obs_rms=jnp.sqrt(jnp.mean(batch["obs"]**2)),
            normalizer_mean_change=jnp.linalg.norm(prior[0]-norm[0]),
            normalizer_std_change=jnp.linalg.norm(jnp.sqrt(prior[1])-jnp.sqrt(norm[1])),
            fresh_normalization_effect=jnp.max(jnp.abs(before_norm-fresh)),
            fresh_raw_mean=fresh.mean(), fresh_min=fresh.min(), fresh_max=fresh.max(),
            fresh_saturation=jnp.mean(jnp.abs(fresh)>=1),
            fresh_thrust=jnp.clip(.5*(1+fresh),0.,1.).mean(),
            collection_raw_mean=batch["mean"].mean(),
            collection_sample_min=batch["action"].min(),
            collection_sample_max=batch["action"].max(),
            thrust=jnp.clip(.5*(1+batch["action"]),0.,1.).mean(),
            fresh_value=vf.mean(), collected_value=batch["value"].mean(),
            value_target=batch["target"].mean(),
            terminated=batch["terminated"].sum(),
            truncated=batch["truncated"].sum(),
            saturation=jnp.mean(jnp.abs(batch["action"]) >= 1),
        )
        log["early_decisions"] = (batch["age"] < 26).sum()
        log["starts"] = jnp.where(rows["reset"],rows["index"],-1)
        updated = {"params": new, "optimizer": opt, "norm": norm, "key": key, "state": state}
        if cfg.matched:
            updated["pool"] = env.batch_reset(jax.random.fold_in(shuffle,11),cfg.num_envs)
        return updated, log

    return update


def save(run, out, step, dense_cfg=None):
    meta = {"update": step, "method": "ppo"}
    if dense_cfg is not None:
        # One transfer per tree. Full snapshots retain the native optimizer,
        # live worlds, replacement pool, key, actor, critic and running moments.
        run = jax.device_get(run)
        meta.update(env_steps=step*dense_cfg.num_envs*dense_cfg.horizon,
                    optimizer_steps=step*dense_cfg.epochs*dense_cfg.minibatches)
    net = {"net": run["params"]["net"], "obs_norm": run["norm"][:2]}
    if dense_cfg is None or step % 32 == 0 or step == dense_cfg.updates:
        checkpoint.save(out / f"ckpt/actor_{step:06d}.npz", {"actor": net}, meta)
    path = out / f"ckpt/full_{step:06d}.npz"
    # The actor alias uses the standalone evaluator's existing checkpoint schema.
    checkpoint.save(path, run if dense_cfg is None else dict(run, actor=net), meta)
    return path


def restore(path, template, step):
    arrays, meta = checkpoint.read(path)
    if meta["update"] != step or meta["method"] != "ppo":
        raise ValueError("Wrong PPO checkpoint")
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite PPO checkpoint")
    return jax.device_put({k: checkpoint.restore(arrays, k, v) for k, v in template.items()})


def train(task, built, seed, out, cfg):
    # A single worker owns the entire timeline. Resume here never starts a new supervisor.
    start = time.monotonic()
    dense = cfg.matched and os.environ.get("PLAYGRAD_DENSE") == "1"
    env = built.env
    out = Path(out)
    (out / "ckpt").mkdir(parents=True, exist_ok=False)
    write_spec(out / "policy_spec.json", task, env, SPEC, {"learner": "ppo"})
    write(
        out / "config.json",
        {
            "values": {
                "run.updates": cfg.updates,
                "run.seed": seed,
                "task.env": task.cfg.env,
                "task.family": task.cfg.family,
                **({"learner.num_envs": cfg.num_envs, "learner.window.horizon": cfg.horizon,
                    "run.full_ckpt_every": 1} if dense else {}),
            },
            "ppo": asdict(cfg),
            "task": built.record,
        },
    )
    optimizer = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adam(cfg.lr))
    update = make_update(env, cfg, optimizer)
    template = initial(env, seed, cfg, optimizer)
    run = template
    save(run, out, 0, cfg if dense else None)
    logs = []
    for i in range(1, cfg.updates + 1):
        before = time.monotonic()
        run, row = update(run)
        row = jax.device_get(row)
        starts = row.pop("starts")
        metrics = {k: v.item() for k, v in row.items()}
        if dense:
            metrics["optimizer_steps"] = i*cfg.epochs*cfg.minibatches
        if not all(math.isfinite(x) for x in metrics.values()):
            raise FloatingPointError(f"Nonfinite PPO metrics at update {i}")
        now = time.monotonic()
        memory = jax.devices()[0].memory_stats() or {}
        logs.append(dict(update=i, env_steps=cfg.num_envs*cfg.horizon*i,
                         elapsed_s=now-start, update_s=now-before, includes_first_compile=i==1,
                         starts=[[int(t),int(k),int(starts[t,k])] for t,k in zip(*np.where(starts>=0))],
                         device_peak_bytes=memory.get("peak_bytes_in_use"), **metrics))
        with (out/"updates.jsonl").open("a") as stream:
            import json
            print(json.dumps(logs[-1],allow_nan=False),file=stream)
        if dense:
            save(run, out, i, cfg)
        elif i % (32 if cfg.matched else 16) == 0 and i != cfg.updates and (cfg.matched or i != cfg.resume_at):
            net = {"net": run["params"]["net"], "obs_norm": run["norm"][:2]}
            checkpoint.save(out/f"ckpt/actor_{i:06d}.npz", {"actor": net}, {"update": i, "method": "ppo"})
        if i == cfg.resume_at and not cfg.matched:
            path = save(run, out, i)
            run = restore(path, template, i)
            write(
                out / "resume.json",
                {
                    "update": i,
                    "checkpoint_sha256": sha(path),
                    "final_update": cfg.updates,
                    "scope": "PPO restore inside the same supervised process",
                },
            )
        if time.monotonic() - start > 300:
            raise TimeoutError("PPO training exceeded 300 seconds")
    if not dense:
        save(run, out, cfg.updates)
    elapsed = time.monotonic() - start
    write(out / "metrics.json", logs)
    change = float(
        optax.tree.norm(jax.tree.map(jnp.subtract, run["params"]["net"], template["params"]["net"]))
    )
    if (
        not math.isfinite(change)
        or change <= 0
        or not any(m["actor_change"] > 0 for m in logs[cfg.resume_at :])
    ):
        raise RuntimeError("Missing finite nonzero PPO actor update")
    record = {
        "method": "ppo",
        "backend": env.engine.backend,
        "seed": seed,
        "train_seconds": elapsed,
        "resumed_at": None if cfg.matched else cfg.resume_at,
        "objective": "kinetix_native",
        "actor_change": change,
        "updates": cfg.updates,
        "transitions": cfg.updates * cfg.horizon * cfg.num_envs,
        "terminated": sum(m["terminated"] for m in logs),
        "truncated": sum(m["truncated"] for m in logs),
    }
    if built.diagnostics:
        record["diagnostics"] = built.diagnostics(reset=True)
    if dense:
        record.update(full_checkpoints=cfg.updates+1, optimizer_steps=cfg.updates*cfg.epochs*cfg.minibatches)
    write(out / "training.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", default="configs/ppo.toml")
    args = parser.parse_args()
    cfg = options(args.config)
    task = ThrustTask(Config())
    built = task.build({"batch_sizes": (cfg.num_envs,)})
    print(train(task, built, args.seed, args.out, cfg))


if __name__ == "__main__":
    main()
