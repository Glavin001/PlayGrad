"""One clipped PPO epoch across masked native Player-1 controls."""

import gzip
import json
import time
from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np
import optax
from nablapo.core.critic import init_norm
from nablapo.nets import actor, critic

from playgrad import inference, mixed, ppo
from playgrad import player_policy as pp
from playgrad.files import sha, write
from playgrad.player_episode import Episode

STEPS, CAP, LANES, PANEL = 32, 16, 4, 8
SPEC = actor.ActorSpec(
    "mlp",
    pp.WIDTH,
    0,
    sum(pp.SIZES),
    hidden=(32, 32),
    activation="silu",
    init="he",
    input_norm=True,
)
apply = actor.make(SPEC)[0]
value_fn = critic.make(activation="silu")


def initialize(seed):
    ka, kc = jax.random.split(jax.random.PRNGKey(seed))
    params = {
        "net": actor.init(ka, SPEC)["net"],
        "critic": critic.init(kc, pp.WIDTH, SPEC.hidden, "he", out_scale=0.01),
    }
    return {
        "params": params,
        "optimizer": mixed.OPT.init(params),
        "norm": init_norm(pp.WIDTH),
        "cursor": jnp.int32(0),
    }


@jax.jit
def predict(params, norm, x):
    return apply({"net": params["net"], "obs_norm": norm[:2]}, x, x[..., :0]), value_fn(
        params["critic"], jnp.clip(x, -10.0, 10.0)
    )


def likelihood(logits, mask, indices):
    legal = jnp.where(mask, logits, -jnp.inf)
    chosen = indices + jnp.asarray(pp.OFFSETS[:-1])
    raw = jnp.take_along_axis(legal, chosen, -1)
    norm = jnp.stack(
        [
            jax.nn.logsumexp(legal[..., a:b], -1)
            for a, b in zip(pp.OFFSETS[:-1], pp.OFFSETS[1:], strict=True)
        ],
        -1,
    )
    return (raw - norm).sum(-1)


def objective(params, norm, batch):
    scores, values = predict(params, norm, batch["obs"])
    logp = likelihood(scores, batch["mask"], batch["indices"])
    actor_loss = ppo.clipped_loss(logp, batch["old_logp"], batch["adv"], 0.2)
    critic_loss = 0.5 * jnp.square(values - batch["target"]).mean()
    return actor_loss + 0.5 * critic_loss, (actor_loss, critic_loss)


@jax.jit
def update(run, batch):
    params = run["params"]
    (_, stats), grad = jax.value_and_grad(objective, has_aux=True)(
        params, run["norm"], batch
    )
    delta, opt = mixed.OPT.update(grad, run["optimizer"], params)
    return {
        **run,
        "params": optax.apply_updates(params, delta),
        "optimizer": opt,
        "cursor": run["cursor"] + 1,
    }, jnp.stack([*stats, optax.global_norm(grad), optax.global_norm(grad["net"])])


def difficulty(task):
    # Exercise real failure termination in arcade. Other games are continuing.
    return 2 if task.endswith("arcade_planar") else 1


def seed_for(task, index, train):
    if not 0 <= index < 65536:
        raise ValueError("seed namespace exhausted")
    return (0xA1000000 if train else 0xA2000000) + 65536 * pp.TASKS.index(task) + index


def collect(tasks, params, norm, seed):
    rng = np.random.default_rng(seed)
    games = [Episode(task, CAP) for task in tasks for _ in range(LANES)]
    seeds = [seed_for(g.task, (i % LANES) * STEPS, True) for i, g in enumerate(games)]
    for game, reset in zip(games, seeds, strict=True):
        game.reset(reset, {"difficulty": difficulty(game.task)})
    rows = []
    for _ in range(STEPS):
        obs = np.stack([pp.encode(g.task, g.state) for g in games])
        mask = np.stack([pp.choices(g.task, g.state)[0] for g in games])
        logits, values = predict(params, norm, obs)
        indices = pp.select(np.asarray(logits), mask, rng)
        age = np.array([g.count for g in games])
        current = np.asarray(seeds, np.uint32)
        for g, idx in zip(games, indices, strict=True):
            g.step(pp.command(g.task, g.state, idx))
        after = np.stack([pp.encode(g.task, g.state) for g in games])
        rows.append(
            {
                "obs": obs,
                "next_obs": after,
                "mask": mask,
                "indices": indices,
                "value": np.asarray(values),
                "logits": np.asarray(logits),
                "age": age,
                "seed": current,
                "reward": np.array([g.state["reward"] for g in games], np.float32),
                "terminated": np.array([g.state["terminated"] for g in games]),
                "truncated": np.array([g.state["truncated"] for g in games]),
            }
        )
        for i, g in enumerate(games):
            if g.state["terminated"] or g.state["truncated"]:
                seeds[i] += 1
                g.reset(seeds[i], {"difficulty": difficulty(g.task)})
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def prepare(tasks, run, rows, seed):
    _, nxt = predict(run["params"], run["norm"], rows["next_obs"])
    adv, target = ppo.gae(
        rows["reward"],
        rows["value"],
        nxt,
        rows["terminated"],
        rows["truncated"],
        0.99,
        0.95,
    )
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in rows.items()}
    old = likelihood(flat["logits"], flat["mask"], flat["indices"])
    norm = np.zeros_like(np.asarray(adv).ravel())
    rng = np.random.default_rng(seed)
    groups = []
    summary = {}
    for task in tasks:
        positions = np.flatnonzero(flat["obs"][:, pp.TASKS.index(task)])
        if len(positions) != STEPS * LANES:
            raise ValueError("missing transitions")
        group = np.asarray(adv).ravel()[positions]
        norm[positions] = (group - group.mean()) / np.sqrt(group.var() + 1e-8)
        groups.append(rng.permutation(positions).reshape(mixed.BATCHES, -1))
        summary[task] = {
            "decisions": len(positions),
            "difficulty": difficulty(task),
            "reward": float(flat["reward"][positions].sum(dtype=float)),
            "positive": int((flat["reward"][positions] > 0).sum()),
            "negative": int((flat["reward"][positions] < 0).sum()),
            "terminated": int(flat["terminated"][positions].sum()),
            "truncated": int(flat["truncated"][positions].sum()),
        }
    order = np.concatenate(groups, axis=1).astype(np.int32)
    for group in order:
        rng.shuffle(group)
    data = {k: flat[k] for k in ("obs", "mask", "indices")}
    data.update(old_logp=old, adv=norm, target=target.ravel())
    return jax.device_put(data), jax.device_put(order), summary


def fit(out, run, data, order):
    run = {**run, "order": order}
    template = jax.tree.map(jnp.zeros_like, run)
    ppo.save(run, out, 0)
    curve = []
    for i in range(mixed.BATCHES):
        if i == mixed.BATCHES // 2:
            loaded = ppo.restore(ppo.save(run, out, i), template, i)
            if not mixed.identical(loaded, run):
                raise ValueError("checkpoint restore differs")
            run = loaded
        batch = jax.tree.map(lambda x, ix=run["order"][i]: x[ix], data)
        run, stats = update(run, batch)
        mixed.finite((run, stats))
        curve.append(
            {
                "update": i + 1,
                "actor_loss": float(stats[0]),
                "critic_loss": float(stats[1]),
                "gradient_norm": float(stats[2]),
                "actor_gradient_norm": float(stats[3]),
            }
        )
    final = ppo.restore(ppo.save(run, out, mixed.BATCHES), template, mixed.BATCHES)
    if not mixed.identical(final, run):
        raise ValueError("final checkpoint differs")
    return final, curve


def evaluate(out, tasks):
    panel = {}
    logs = []
    for task in tasks:
        groups = {}
        for mode in ("wait", "initial", "trained"):
            episodes = []
            for i in range(PANEL):
                seed = seed_for(task, i, False)
                env = Episode(task, CAP)
                s = env.reset(seed, {"difficulty": difficulty(task)})
                history = []
                while not (s["terminated"] or s["truncated"]):
                    cmd = (
                        {}
                        if mode == "wait"
                        else pp.action(
                            out, task, s, 0 if mode == "initial" else mixed.BATCHES
                        )
                    )
                    s = env.step(cmd)
                    history.append([cmd, float(s["reward"])])
                score = sum(row[1] for row in history)
                if not np.isclose(score, s["score"]):
                    raise ValueError("reward decomposition failed")
                episodes.append(
                    {
                        "seed": seed,
                        "return": score,
                        "steps": env.count,
                        "terminated": s["terminated"],
                        "truncated": s["truncated"],
                        "reason": s.get("reason"),
                    }
                )
                logs.append(
                    {
                        "task": task,
                        "mode": mode,
                        "seed": seed,
                        "actions_rewards": history,
                    }
                )
            groups[mode] = {
                "mean_return": float(np.mean([e["return"] for e in episodes])),
                "episodes": episodes,
                "steps": sum(e["steps"] for e in episodes),
            }
        panel[task] = groups
    (out / "scores.json.gz").write_bytes(
        gzip.compress(
            json.dumps(logs, allow_nan=False, separators=(",", ":")).encode(), mtime=0
        )
    )
    return panel


def train(out, tasks, seed):
    if jax.default_backend() != "cpu":
        raise ValueError("CPU required")
    start = time.monotonic()
    keys = np.random.SeedSequence(seed).generate_state(3).tolist()
    write(
        out / "policy_spec.json",
        {
            "network": asdict(SPEC),
            "tasks": pp.TASKS,
            "sizes": pp.SIZES,
            "training_tasks": tasks,
            "commands": "200 ms native keys, relative pointer, click and hold",
        },
    )
    (out / "ckpt").mkdir()
    initial = initialize(keys[0])
    tick = time.monotonic()
    rows = collect(tasks, initial["params"], initial["norm"], keys[1])
    elapsed = time.monotonic() - tick
    data, order, summary = prepare(tasks, initial, rows, keys[2])
    mixed.finite((data, rows))
    np.savez_compressed(
        out / "rollout.npz",
        **rows,
        adv=data["adv"],
        target=data["target"],
        old_logp=data["old_logp"],
    )
    final, curve = fit(out, initial, data, order)
    if mixed.identical(initial["params"]["net"], final["params"]["net"]):
        raise ValueError("no actor change")
    x = rows["obs"].reshape(-1, pp.WIDTH)
    errors = []
    for step, run in ((0, initial), (mixed.BATCHES, final)):
        predicted = inference.load(out, step, raw=True)(x)
        expected = np.asarray(predict(run["params"], run["norm"], x)[0])
        errors.append(float(np.abs(predicted - expected).max()))
    if not max(errors) <= 1e-4:
        raise ValueError("export error")
    training = time.monotonic() - start
    evaluation = evaluate(out, tasks)
    decisions = int(rows["reward"].size)
    result = {
        "tasks": list(tasks),
        "seed": seed,
        "network_collection_shuffle_seeds": keys,
        "method": "masked categorical PPO",
        "backend": "cpu",
        "horizon": STEPS,
        "lanes_per_task": LANES,
        "decision_limit": CAP,
        "training_decisions": decisions,
        "training": summary,
        "evaluation": evaluation,
        "evaluation_decisions": sum(
            g["steps"] for methods in evaluation.values() for g in methods.values()
        ),
        "epochs": 1,
        "updates": mixed.BATCHES,
        "restored_at": mixed.BATCHES // 2,
        "export_error": errors,
        "actor_parameters": sum(
            a.size for a in jax.tree.leaves(final["params"]["net"])
        ),
        "collection_seconds": elapsed,
        "collection_per_second": decisions / elapsed,
        "training_seconds": training,
        "worker_seconds": time.monotonic() - start,
        "curve": curve,
        "resources": mixed.cgroup(),
        "jax": jax.__version__,
        "source_sha256": {
            p: sha(p)
            for p in (
                "playgrad/player_epoch.py",
                "playgrad/player_policy.py",
                "playgrad/player_episode.py",
                "playgrad/mixed.py",
                "playgrad/ppo.py",
                "scripts/player_epoch.py",
            )
        },
        "artifact_sha256": {
            str(p.relative_to(out)): sha(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }
    write(out / "evaluation.json", result)
    print(
        "trained",
        len(tasks),
        "games,",
        decisions,
        "decisions in",
        training,
        "seconds",
        flush=True,
    )
