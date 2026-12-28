"""One mixed state-policy epoch. Environment transitions stay outside JAX gradients."""

import gzip
import json
import resource
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import optax
from nablapo.core.critic import init_norm
from nablapo.nets import actor, critic

from playgrad import aim, aim2d, inference, ppo, procedural, runtime
from playgrad.families import inputs
from playgrad.family_task import commands, features
from playgrad.files import read, sha, write
from playgrad.levels import Level
from playgrad.physics import load
from playgrad.procedural.partition import fingerprint, seed_for

TASKS = ("kinetix/procedural/s", runtime.AIM2D, runtime.AIM)
WIDTH, CAP, BATCHES = 64, 16, 8
SIGMA = 0.30
SPEC = actor.ActorSpec(
    "mlp", WIDTH, 0, 6, hidden=(32, 32), activation="silu", init="he", input_norm=True
)
policy = actor.make(SPEC)[0]
value_fn = critic.make(activation="silu")
OPT = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.0003))


def generate(index, count):
    """Only random proposals. Named geometry is hashed solely for overlap detection."""
    seeds = [
        seed_for("s", split, index + i)
        for split, n in (("train", count), ("dev", count // 2))
        for i in range(n)
    ]
    scenes = procedural.sample("random", size="s", seeds=seeds)
    named = {
        fingerprint(load(name)) for name in read("locks/inventory.json")["kinetix"]
    }
    found = set()
    items = []
    for i, (seed, scene) in enumerate(zip(seeds, scenes, strict=True)):
        key = fingerprint(scene)
        if key in named or key in found:
            raise ValueError("duplicate training, development or named layout")
        found.add(key)
        items.append(
            {
                "seed": seed,
                "split": "train" if i < count else "dev",
                "canonical": key,
                "scene": scene,
            }
        )
    return items


class World:
    """A logical lane. MuJoCo layout compilation is shared across its resets."""

    def __init__(self, task, seed, level=None):
        self.task, self.seed, self.level = task, seed, level
        self.active = inputs(level)[0] if level is not None else [0, 1]
        self.mask = np.isin(np.arange(6), self.active)
        self.resets = 0
        self.steps = 0
        self.reset()

    def reset(self):
        if self.level is not None:
            self.state = self.level.reset()
        else:
            self.state = runtime.reset(TASKS[self.task], self.seed + self.resets)
        self.resets += 1
        self.steps = 0

    def obs(self):
        s = self.state
        if self.level is not None:
            values = features(self.level, np.asarray(s["q"]), np.asarray(s["v"])) / 5.0
        elif self.task == 1:
            values = (np.array(s["target"]) - s["cursor"]) / aim2d.SIZE
        else:
            d = np.array(s["target"]) - s["view"]
            values = np.array([np.arctan2(np.sin(d[0]), np.cos(d[0])), d[1]]) / aim.GAIN
        if len(values) > WIDTH - 9 or not np.isfinite(values).all():
            raise ValueError("invalid feature buffer")
        x = np.zeros(WIDTH, np.float32)
        x[self.task] = 1
        x[3:9] = self.mask
        x[9 : 9 + len(values)] = values
        return x

    def advance(self, latent):
        if self.level is not None:
            action = (
                commands(latent[self.active], self.active)
                if self.active
                else np.zeros(6)
            )
            s = self.level.step(self.state, action)
            if not np.isfinite(np.r_[s["q"], s["v"], s["warm"], s["distance"]]).all():
                raise FloatingPointError("invalid physical state")
            event = s["event"]
        else:
            dx, dy = np.rint(1000 * np.clip(latent[:2], -1.0, 1.0)).astype(int)
            action = np.array([dx, dy, 1, 0, 0, 0])
            s = runtime.step(TASKS[self.task], self.state, action[:3].tolist())
            event = s["hits"] - self.state["hits"]
        self.steps += 1
        self.state = s
        term = bool(s["terminated"])
        trunc = bool(s["truncated"] or (self.steps == CAP and not term))
        result = (
            self.obs(),
            s["reward"],
            event,
            term,
            trunc,
            action,
            len(s.get("contacts", [])),
        )
        if term or trunc:
            self.reset()
        return result


def worlds(items, split):
    physical = [
        World(0, row["seed"], Level(str(row["seed"]), scene=row["scene"]))
        for row in items
        if row["split"] == split
    ]
    base = 0x81000000 if split == "train" else 0x82000000
    other = [
        World(t, base + 65536 * t + 256 * i)
        for t in (1, 2)
        for i in range(len(physical) // 2)
    ]
    return physical + other


def initialize(seed):
    ka, kc = jax.random.split(jax.random.PRNGKey(seed))
    p = {
        "net": actor.init(ka, SPEC)["net"],
        "critic": critic.init(kc, WIDTH, SPEC.hidden, "he", out_scale=0.01),
    }
    return {
        "params": p,
        "norm": init_norm(WIDTH),
        "optimizer": OPT.init(p),
        "cursor": jnp.int32(0),
    }


@jax.jit
def predict(params, norm, x):
    return policy(
        {"net": params["net"], "obs_norm": norm[:2]}, x, x[..., :0]
    ), value_fn(params["critic"], jnp.clip(x, -10.0, 10.0))


def collect(lanes, steps, decision, seed=None):
    task = np.array([w.task for w in lanes], np.int32)
    mask = np.stack([w.mask for w in lanes])
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(steps):
        x = np.stack([w.obs() for w in lanes])
        mu = decision(x)
        raw = (
            mu
            if seed is None
            else mu + SIGMA * rng.standard_normal(mu.shape, dtype=np.float32)
        )
        age = np.array([w.steps for w in lanes])
        transitions = [w.advance(a) for w, a in zip(lanes, raw, strict=True)]
        nxt, reward, event, term, trunc, native, contacts = map(
            np.stack, zip(*transitions, strict=True)
        )
        rows.append(
            {
                "obs": x,
                "next_obs": nxt,
                "mean": mu,
                "sample": raw,
                "native": native,
                "task": task,
                "reward": reward.astype(np.float32),
                "event": event,
                "age": age,
                "terminated": term,
                "truncated": trunc,
                "mask": mask,
                "contacts": contacts,
            }
        )
    batch = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    if any(not np.isfinite(v).all() for v in batch.values()):
        raise FloatingPointError("nonfinite rollout")
    return batch


def masked_logp(raw, mu, mask):
    # Likelihood is on pre-clip, pre-round samples. Fixed click has no policy output.
    difference = jnp.where(mask, (raw - mu) / SIGMA, 0.0)
    return -0.5 * jnp.square(difference).sum(-1)  # identical fixed normalizers cancel


def prepare(run, batch, seed):
    params, norm = run["params"], run["norm"]
    old, value = predict(params, norm, batch["obs"])
    _, after = predict(params, norm, batch["next_obs"])
    adv, target = ppo.gae(
        batch["reward"],
        value,
        after,
        batch["terminated"],
        batch["truncated"],
        0.99,
        0.95,
    )
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in batch.items()}
    # Standardize within each task over controllable lanes only.
    active = flat["mask"].any(1)
    normalized = np.zeros_like(np.asarray(adv).ravel())
    rng = np.random.default_rng(seed)
    groups = []
    for task in range(3):
        rows = np.flatnonzero(flat["task"] == task)
        eligible = rows[active[rows]]
        if not len(eligible):
            raise ValueError("no controllable lanes")
        values = np.asarray(adv).ravel()[eligible]
        normalized[eligible] = (values - values.mean()) / np.sqrt(values.var() + 1e-8)
        groups.append(rng.permutation(rows).reshape(BATCHES, -1))
    schedule = np.concatenate(groups, axis=1).astype(np.int32)
    for group in schedule:
        rng.shuffle(group)
    data = {k: flat[k] for k in ("obs", "sample", "mask")}
    data.update(
        old_logp=masked_logp(batch["sample"], old, batch["mask"]).ravel(),
        target=target.ravel(),
        adv=normalized,
    )
    return jax.device_put(data), schedule


def objective(params, norm, batch):
    mu, value = predict(params, norm, batch["obs"])
    logp = masked_logp(batch["sample"], mu, batch["mask"])
    pg = ppo.clipped_loss(logp, batch["old_logp"], batch["adv"], 0.2)
    vf = 0.5 * jnp.square(value - batch["target"]).mean()
    return pg + 0.5 * vf, (
        pg,
        vf,
        jnp.mean(jnp.abs(jnp.exp(logp - batch["old_logp"]) - 1) > 0.2),
    )


@jax.jit
def update(run, batch):
    params = run["params"]
    (_, stats), grads = jax.value_and_grad(objective, has_aux=True)(
        params, run["norm"], batch
    )
    delta, opt = OPT.update(grads, run["optimizer"], params)
    nxt = {
        **run,
        "optimizer": opt,
        "params": optax.apply_updates(params, delta),
        "cursor": run["cursor"] + 1,
    }
    return nxt, jnp.stack(
        [*stats, optax.global_norm(grads), optax.global_norm(grads["net"])]
    )


def gradient_audit(run, data):
    # Mask the same full batch in turn to isolate each task's contribution.
    def part(params, task):
        take = data["obs"][:, task]
        masked = {**data, "adv": data["adv"] * take}
        return objective(params, run["norm"], masked)[0]

    norm = jax.jit(
        lambda task: optax.global_norm(jax.grad(part)(run["params"], task)["net"])
    )
    return {task: float(norm(i)) for i, task in enumerate(TASKS)}


def metrics(data):
    groups = {}
    for i, name in enumerate(TASKS):
        m = data["task"] == i
        events = data["event"][m]
        groups[name] = {
            "steps": int(m.sum()),
            "native_reward": float(data["reward"][m].sum(dtype=float)),
            "positive_events": int((events == 1).sum()),
            "hazards": int((events == -1).sum()),
            "terminated": int(data["terminated"][m].sum()),
            "truncated": int(data["truncated"][m].sum()),
            "contact_pairs": int(data["contacts"][m].sum()),
            "no_controls": int((~data["mask"][m].any(1)).sum()),
            "saturation": float((abs(data["sample"][m][data["mask"][m]]) >= 1).mean()),
        }
    return groups


def finite(tree):
    if not all(np.isfinite(x).all() for x in jax.tree.leaves(jax.device_get(tree))):
        raise FloatingPointError("invalid learner state")


def identical(a, b):
    return jax.tree.structure(a) == jax.tree.structure(b) and all(
        np.array_equal(x, y)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


def fit(out, initial, data, order):
    """Restore model, normalizer, optimizer and sampler mid-epoch. Read frozen data anew."""
    run = {**initial, "order": jax.device_put(order)}
    template = jax.tree.map(jnp.zeros_like, run)
    batch_path = out / "minibatches.npz"
    np.savez_compressed(batch_path, **jax.device_get(data))
    ppo.save(run, out, 0)
    curve = []

    def advance(run, examples):
        indices = run["order"][int(run["cursor"])]
        batch = jax.tree.map(lambda a: a[indices], examples)
        nxt, stats = update(run, batch)
        finite((nxt, stats))
        return nxt, np.asarray(stats)

    for step in range(BATCHES):
        if step == BATCHES // 2:
            checkpoint = ppo.save(run, out, step)
            control = run
            run = ppo.restore(checkpoint, template, step)
            if not identical(control, run):
                raise ValueError("midpoint restore differs")
            with np.load(batch_path, allow_pickle=False) as z:
                frozen_data = jax.device_put({k: z[k] for k in z.files})
            if not identical(frozen_data, data):
                raise ValueError("restored batch differs")
        start = time.monotonic()
        run, stats = advance(run, data if step < BATCHES // 2 else frozen_data)
        elapsed = time.monotonic() - start
        if step >= BATCHES // 2:
            control, control_stats = advance(control, data)
            if not identical(control, run) or not np.array_equal(control_stats, stats):
                raise ValueError("restart divergence")
        curve.append(
            {
                "step": step + 1,
                "seconds": elapsed,
                "actor_loss": float(stats[0]),
                "critic_loss": float(stats[1]),
                "clipped_fraction": float(stats[2]),
                "preclip_gradient_norm": float(stats[3]),
                "actor_gradient_norm": float(stats[4]),
            }
        )
    path = ppo.save(run, out, BATCHES)
    loaded = ppo.restore(path, template, BATCHES)
    if not identical(loaded, run) or identical(
        loaded["params"]["net"], initial["params"]["net"]
    ):
        raise ValueError("final checkpoint invalid or unchanged")
    return loaded, curve


def cgroup():
    info = {}
    for k in (
        "memory.max",
        "memory.peak",
        "memory.current",
        "cpu.max",
        "memory.events",
    ):
        p = Path("/sys/fs/cgroup") / k
        if p.is_file():
            info[k] = p.read_text().strip()
    return info


def train(out, index=178320, count=16, steps=64):
    if count < 2 or count % 2 or steps % BATCHES:
        raise ValueError("need even Kinetix count and a multiple of eight steps")
    if jax.default_backend() != "cpu":
        raise ValueError("mixed pilot requires CPU")
    start = time.monotonic()
    resources = {"entry": cgroup()}
    times = {}
    entries = generate(index, count)
    write(
        out / "policy_spec.json",
        {
            "network": asdict(SPEC),
            "tasks": TASKS,
            "control": "six latent controls, masked by binding",
        },
    )
    (out / "scenes.json.gz").write_bytes(
        gzip.compress(json.dumps(entries, allow_nan=False).encode(), mtime=0)
    )
    times["generate"] = time.monotonic() - start
    resources["generated"] = cgroup()
    seeds = {
        stream: seed_for("s", "train", index, stream)
        for stream in ("network", "control")
    }
    seeds["shuffle"] = seed_for("s", "train", index + 1, "control")
    tick = time.monotonic()
    initial = initialize(seeds["network"])
    lanes = worlds(entries, "train")
    manifest = [
        {"task": TASKS[w.task], "seed": w.seed, "active": w.active} for w in lanes
    ]
    (out / "ckpt").mkdir()
    times["models_and_initialization"] = time.monotonic() - tick
    tick = time.monotonic()
    batch = collect(
        lanes,
        steps,
        lambda x: np.asarray(predict(initial["params"], initial["norm"], x)[0]),
        seeds["control"],
    )
    times["collection"] = time.monotonic() - tick
    resources["rollout"] = cgroup()
    tick = time.monotonic()
    data, order = prepare(initial, batch, seeds["shuffle"])
    np.savez_compressed(out / "rollout.npz", **batch)
    finite(data)
    times["advantages_and_storage"] = time.monotonic() - tick
    tick = time.monotonic()
    contributions = gradient_audit(initial, data)
    times["gradient_audit"] = time.monotonic() - tick
    tick = time.monotonic()
    final, curve = fit(out, initial, data, order)
    times["optimization_including_recovery_check"] = time.monotonic() - tick
    resources["trained"] = cgroup()
    tick = time.monotonic()
    # Frozen actions on the same complete development panel in both conditions.
    exports = {}
    for step, state in [(0, initial), (BATCHES, final)]:
        x = batch["obs"].reshape(-1, WIDTH)
        export = inference.load(out, step, raw=True)
        predicted = export(x)
        expected = np.asarray(predict(state["params"], state["norm"], x)[0])
        delta = float(np.abs(predicted - expected).max())
        if not delta <= 1e-4:
            raise ValueError("NumPy actor mismatch")
        panel = worlds(entries, "dev")
        evaluation = collect(panel, CAP, export)
        np.savez_compressed(out / f"dev-{step}.npz", **evaluation)
        exports[step] = {
            "max_action_error": delta,
            "panel": metrics(evaluation),
            "seeds": [w.seed for w in panel],
        }
    times["development"] = time.monotonic() - tick
    resources["final"] = cgroup()
    elapsed = time.monotonic() - start
    total = int(batch["task"].size)
    params = {
        k: sum(a.size for a in jax.tree.leaves(v)) for k, v in initial["params"].items()
    }
    report = {
        "backend": {
            "learner": "JAX CPU",
            "kinetix": "MuJoCo CPU",
            "player1": "JAX CPU",
        },
        "method": "One clipped PPO epoch with masked Gaussian likelihoods",
        "gradients": "Shared actor and critic only. All environment steps and native rewards are detached.",
        "versions": {
            "jax": jax.__version__,
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        },
        "index": index,
        "seeds": seeds,
        "physical_train_draws": count,
        "physical_dev_draws": count // 2,
        "worlds": manifest,
        "horizon": steps,
        "wrapper_limit": CAP,
        "parameters": params,
        "batch_size": int(order.shape[1]),
        "decisions": total,
        "minibatches": BATCHES,
        "train": metrics(batch),
        "initial_actor_gradient_norm_by_task": contributions,
        "optimization": {
            "gamma": 0.99,
            "lambda": 0.95,
            "sigma": SIGMA,
            "adam_lr": 0.0003,
            "ppo_clip": 0.2,
            "global_gradient_clip": 1.0,
            "critic_coefficient": 0.5,
        },
        "development": exports,
        "curve": curve,
        "recovery": {
            "step": BATCHES // 2,
            "matched_subsequent_updates": BATCHES // 2,
            "bitwise_equal": True,
        },
        "seconds": times,
        "worker_seconds": elapsed,
        "collection_decisions_per_second": total / times["collection"],
        "worker_training_decisions_per_second": total / elapsed,
        "resources": resources,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "max_child_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "artifacts": {
            str(p.relative_to(out)): sha(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
        "sources": {
            p: sha(p)
            for p in (
                "playgrad/mixed.py",
                "scripts/mixed_epoch.py",
                "playgrad/ppo.py",
                "playgrad/family_task.py",
                "playgrad/levels.py",
                "playgrad/aim.py",
                "playgrad/aim2d.py",
                "playgrad/runtime.py",
                "playgrad/procedural/worker.py",
                "playgrad/procedural/partition.py",
                "locks/inventory.json",
            )
        },
    }
    write(out / "evaluation.json", report)
    print(
        total,
        "training decisions",
        elapsed,
        "worker seconds",
        metrics(batch),
        flush=True,
    )
