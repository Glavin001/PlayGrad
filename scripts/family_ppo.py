"""Dense PPO for the same family states, actions and reset sampler as NablaPO."""

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import optax
from nablapo.core.critic import init_norm
from nablapo.nets import actor, critic
from nablapo.policy.spec import write_spec

from playgrad import gpu_task, ppo
from playgrad.families import digest
from playgrad.family_task import Config, FamilyTask, commands, features, load_family, velocities, verify_planar_states
from playgrad.files import sha, write


def initial(env, seed, cfg, spec, optimizer):
    """Same initialization keys, rotated reset pool, and statistics as PPO/H4."""
    key, ka, kc = jax.random.split(jax.random.PRNGKey(seed), 3)
    key, kr = jax.random.split(jax.random.fold_in(key, 0))
    n = cfg.num_envs
    pool = env.batch_reset(jax.random.fold_in(kr, 5), n)
    offset = jax.random.randint(jax.random.split(kr)[0], (), 0, n)
    state = jax.tree.map(lambda a: a[(jnp.arange(n) + offset) % n], pool)
    params = {
        "net": actor.init(ka, spec)["net"],
        "critic": critic.init(kc, spec.hist_dim, spec.hidden, "he", out_scale=0.01),
        "log_sigma": jnp.full((spec.action_dim,), math.log(cfg.sigma)),
    }
    return {
        "params": params,
        "norm": init_norm(spec.hist_dim),
        "optimizer": optimizer.init(params),
        "key": key,
        "state": state,
        "pool": pool,
    }


def train(package, seed, out, updates=64, *, planar=False):
    start = time.monotonic()
    level, _, _, info = load_family(package, planar)
    task = FamilyTask(Config(env=level.level_id, package=str(package), planar=planar))
    built = task.build({"batch_sizes": (32,)})
    env = built.env
    cfg = replace(ppo.options(), matched=True, updates=updates, resume_at=updates // 2)
    spec = replace(ppo.SPEC, hist_dim=env.obs.hist_dim, action_dim=env.action_dim)
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip), optax.adam(cfg.lr)
    )
    original = initial(env, seed, cfg, spec, optimizer)
    run = original
    (out / "ckpt").mkdir(parents=True, exist_ok=False)
    write_spec(out / "policy_spec.json", task, env, spec, {"learner": "ppo"})
    write(
        out / "config.json",
        {
            "values": {
                "task.env": level.level_id,
                "task.family": task.name,
                **({"task.planar": True} if planar else {}),
                "run.seed": seed,
                "run.updates": updates,
                "learner.window.horizon": cfg.horizon,
                "learner.num_envs": cfg.num_envs,
            },
            "ppo": asdict(cfg),
            "task": built.record,
        },
    )
    history = []

    def save(u):
        full = ppo.save(run, out, u)
        history.append(
            {
                "update": u,
                "env_steps": u * cfg.num_envs * cfg.horizon,
                "full": sha(full),
                "actor": sha(out / f"ckpt/actor_{u:06d}.npz"),
            }
        )

    save(0)
    steps, advantage, logs = [], [], []
    physical = env.batch_step

    def record_step(s, a):
        after = physical(s, a)
        jax.debug.callback(
            steps.append,
            {
                "cobs_pre": s.residual,
                "cobs": after.residual,
                "index": s.index,
                "action": a,
                "term_age": s.scene.step,
                "term_event": after.scene.event,
                "term": env.terminated(after),
                "done": env.terminated(after) | env.truncated(after),
            },
            ordered=True,
        )
        return after

    gae = ppo.gae

    def record_gae(reward, value, v2, term, trunc, gamma, lam):
        adv, target = gae(reward, value, v2, term, trunc, gamma, lam)
        jax.debug.callback(
            advantage.append,
            {"r": reward, "value": value, "v2": v2, "adv": adv, "target": target},
            ordered=True,
        )
        return adv, target

    # The common PPO function references its H4 MLP and its fresh-start
    # diagnostic by module name. Replace these bindings only in this worker.
    with (
        patch.object(ppo, "policy", actor.make(spec)[0]),
        patch.object(gpu_task, "features", lambda q, v: features(level, q, v, jnp)),
        patch.object(env, "batch_step", record_step),
        patch.object(ppo, "gae", record_gae),
    ):
        update = ppo.make_update(env, cfg, optimizer)
        for u in range(1, updates + 1):
            before = time.monotonic()
            run, log = update(run)
            record = jax.device_get(log)
            starts = record.pop("starts")
            save(u)
            metrics = {
                k: v.item()
                for k, v in record.items()
                if k not in ("thrust", "fresh_thrust")
            }
            if not all(math.isfinite(x) for x in metrics.values()):
                raise FloatingPointError("Invalid PPO metrics")
            metrics.update(
                update=u,
                env_steps=u * cfg.num_envs * cfg.horizon,
                update_s=time.monotonic() - before,
                starts=[
                    [int(t), int(k), int(starts[t, k])]
                    for t, k in zip(*np.where(starts >= 0), strict=True)
                ],
            )
            logs.append(metrics)
            with (out / "updates.jsonl").open("a") as f:
                print(json.dumps(metrics, allow_nan=False), file=f)
        jax.effects_barrier()
    if len(steps) != updates * cfg.horizon or len(advantage) != updates:
        raise ValueError("Incomplete PPO tape")
    tape = {
        k: np.stack([np.asarray(x[k]) for x in steps]).reshape(
            (updates, cfg.horizon, *steps[0][k].shape)
        )
        for k in steps[0]
    }
    tape.update(
        {k: np.stack([np.asarray(x[k]) for x in advantage]) for k in advantage[0]}
    )
    tape["commands"] = commands(tape["action"], env.active)
    np.savez_compressed(out / "windows.npz", **tape)
    write(
        out / "history.json",
        {
            "rows": history,
            "updates": updates,
            "windows": sha(out / "windows.npz"),
            "method": "ppo",
            "uninterrupted": True,
            "rollout": ["key", "state", "pool"],
        },
    )
    write(out / "metrics.json", logs)
    change = float(
        optax.tree.norm(
            jax.tree.map(jnp.subtract, run["params"]["net"], original["params"]["net"])
        )
    )
    if not math.isfinite(change) or change <= 0:
        raise RuntimeError("Missing finite nonzero PPO policy update")
    report = {
        "method": "ppo",
        "level": level.level_id,
        "updates": updates,
        "seed": seed,
        "active": info["active"],
        "scene_sha256": info["scene_sha256"],
        "xml_sha256": info["xml_sha256"],
        "reset_pool_sha256": digest(velocities(level).tolist()),
        "objective": "kinetix_native",
        "training_resets": 128,
        "train_seconds": time.monotonic() - start,
        "uninterrupted": True,
        "actor_change": change,
        "transitions": updates * cfg.num_envs * cfg.horizon,
        "episode_starts": sum(len(log["starts"]) for log in logs),
        "checkpoints": list(range(updates + 1)),
    }
    if planar:
        verify_planar_states(out, updates, "ppo")
        report.update(backend=built.record["physics"]["backend"],
                      source_xml_sha256=info["source_xml_sha256"],
                      library_signature=info["library_signature"], reset_sha256=info["reset_sha256"])
    if built.diagnostics:
        report["diagnostics"] = built.diagnostics(reset=True)
    write(out / "training.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--planar", action="store_true")
    args = parser.parse_args()
    print(train(args.package, args.seed, args.out, args.updates, planar=args.planar))
