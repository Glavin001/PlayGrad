"""One uniform, development-only procedural epoch on the CPU Level backend."""

import gzip
import json
import time

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import optax

from playgrad import entity_policy as policy
from playgrad import mixed, ppo, procedural
from playgrad.files import read, sha, write
from playgrad.levels import Level
from playgrad.physics import load
from playgrad.procedural.partition import digest, fingerprint, seed_for

SIZES = "sml"
TRAIN, DEV, WINDOW = 10, 4, 64
INDEX = 530000


def generate():
    """Use separate seed namespaces. Fail closed on duplicates without resampling."""
    blocked = {
        fingerprint(load(name)) for name in read("locks/inventory.json")["kinetix"]
    }
    rows = []
    for size in SIZES:
        keys = [
            (split, seed_for(size, split, INDEX + i))
            for split, n in (("train", TRAIN), ("dev", DEV))
            for i in range(n)
        ]
        scenes = procedural.sample("random", size=size, seeds=[s for _, s in keys])
        for (split, seed), scene in zip(keys, scenes, strict=True):
            key = fingerprint(scene)
            if key in blocked:
                raise ValueError("repeated or named physical scene")
            blocked.add(key)
            rows.append(
                {
                    "split": split,
                    "seed": seed,
                    "size": size,
                    "canonical": key,
                    "scene": scene,
                }
            )
        print("generated", size, len(keys), flush=True)
    return rows


class Lane(mixed.World):
    def __init__(self, row):
        super().__init__(
            SIZES.index(row["size"]),
            row["seed"],
            Level(str(row["seed"]), scene=row["scene"]),
        )
        self.observer = policy.Observer(self.level)

    def obs(self):
        return self.observer(self.state)


def initialize():
    run = mixed.initialize(seed_for("s", "train", INDEX, "network"))
    enc = policy.encoder(seed_for("s", "train", INDEX + 1, "network"))
    params = run["params"]
    params["net"] = {"head": params["net"], "encoder": enc}
    run["optimizer"] = mixed.OPT.init(params)
    return run


def prepare(run, batch):
    def values(x):
        return policy.predict(run["params"], run["norm"], x)[1]

    adv, target = ppo.gae(
        batch["reward"],
        values(batch["obs"]),
        values(batch["next_obs"]),
        batch["terminated"],
        batch["truncated"],
        0.99,
        0.95,
    )
    old = mixed.masked_logp(batch["sample"], batch["mean"], batch["mask"])
    data = {
        k: batch[k].reshape(-1, *batch[k].shape[2:]) for k in ("obs", "mask", "sample")
    }
    normalized = np.zeros(adv.size, np.float32)
    order = []
    rng = np.random.default_rng(seed_for("s", "train", INDEX + 1, "control"))
    for i in range(len(SIZES)):
        group = np.flatnonzero(batch["task"].ravel() == i)
        eligible = group[data["mask"][group].any(-1)]
        if len(eligible):
            normalized[eligible] = ppo.standardize(adv.ravel()[eligible])
        order.append(rng.permutation(group).reshape(mixed.BATCHES, -1))
    data.update(adv=normalized, target=target.ravel(), old_logp=old.ravel())
    return jax.device_put(data), jnp.asarray(np.concatenate(order, axis=1), jnp.int32)


def loss(params, norm, batch):
    mean, v = policy.predict(params, norm, batch["obs"])
    logp = mixed.masked_logp(batch["sample"], mean, batch["mask"])
    actor = ppo.clipped_loss(logp, batch["old_logp"], batch["adv"], 0.2)
    critic = 0.5 * jnp.square(v - batch["target"]).mean()
    return actor + 0.5 * critic, (actor, critic)


@jax.jit
def update(run, batch):
    (_, metrics), grad = jax.value_and_grad(loss, has_aux=True)(
        run["params"], run["norm"], batch
    )
    delta, opt = mixed.OPT.update(grad, run["optimizer"], run["params"])
    state = {
        **run,
        "params": optax.apply_updates(run["params"], delta),
        "optimizer": opt,
        "cursor": run["cursor"] + 1,
    }
    return state, jnp.stack(
        [*metrics, optax.tree.norm(grad["net"]["encoder"]), optax.tree.norm(grad)]
    )


def fit(out, run, batch):
    data, order = prepare(run, batch)
    run = {**run, "order": order}
    template = jax.tree.map(jnp.zeros_like, run)
    curve = []
    ppo.save(run, out, 0)
    for i in range(mixed.BATCHES):
        if i == mixed.BATCHES // 2:
            restored = ppo.restore(ppo.save(run, out, i), template, i)
            if not mixed.identical(run, restored):
                raise ValueError("optimizer restore differs")
            run = restored
        sub = jax.tree.map(lambda x, ix=run["order"][i]: x[ix], data)
        run, stats = update(run, sub)
        mixed.finite((run, stats))
        curve.append(
            {
                "update": i + 1,
                "policy_loss": float(stats[0]),
                "value_loss": float(stats[1]),
                "encoder_grad_norm": float(stats[2]),
                "grad_norm": float(stats[3]),
            }
        )
    ppo.save(run, out, mixed.BATCHES)
    return run, curve


def episode(lane, actor):
    state = lane.level.reset()
    controls = []
    rewards = []
    for _ in range(WINDOW):
        cmd = [0.0] * 6 if actor is None else policy.action(actor, lane.observer, state)
        if any(v for v, m in zip(cmd, lane.mask, strict=True) if not m):
            raise ValueError("inactive binding")
        state = lane.level.step(state, cmd)
        if not np.isfinite(
            np.r_[state["q"], state["v"], state["warm"], state["score"]]
        ).all():
            raise FloatingPointError("nonfinite development state")
        controls.append(cmd)
        rewards.append(state["reward"])
        if state["terminated"] or state["truncated"]:
            break
    if not np.isclose(sum(rewards), state["score"]):
        raise ValueError("invalid score")
    return {
        "score": state["score"],
        "steps": state["step"],
        "event": state["event"],
        "terminated": state["terminated"],
        "truncated": state["truncated"],
        "window_end": not (state["terminated"] or state["truncated"]),
        "commands_sha256": digest(controls),
        "final_sha256": digest(state),
    }


def evaluate(out, rows):
    actors = {
        "idle": None,
        "initial": policy.load(out, 0),
        "trained": policy.load(out, mixed.BATCHES),
    }
    episodes = []
    for row in rows:
        if row["split"] != "dev":
            continue
        lane = Lane(row)
        episodes.append(
            dict(
                seed=row["seed"],
                size=row["size"],
                active=lane.active,
                **{k: episode(lane, a) for k, a in actors.items()},
            )
        )
    metrics = {}
    for size in [*SIZES, "all"]:
        trials = [r for r in episodes if size == "all" or r["size"] == size]
        metrics[size] = {
            mode: {
                "mean_score": float(np.mean([r[mode]["score"] for r in trials])),
                "wins": sum(r[mode]["event"] == 1 for r in trials),
                "failures": sum(r[mode]["event"] == -1 for r in trials),
                "decisions": sum(r[mode]["steps"] for r in trials),
            }
            for mode in actors
        }
    return {"episodes": episodes, "metrics": metrics}


def train(out):
    start = time.monotonic()
    if jax.default_backend() != "cpu":
        raise ValueError("this pilot requires CPU")
    rows = generate()
    (out / "scenes.json.gz").write_bytes(
        gzip.compress(
            json.dumps(
                rows, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode(),
            mtime=0,
        )
    )
    (out / "ckpt").mkdir()
    lanes = [Lane(row) for row in rows if row["split"] == "train"]
    init = initialize()
    seed = seed_for("s", "train", INDEX, "control")
    ready = time.monotonic()
    batch = mixed.collect(
        lanes,
        mixed.CAP,
        lambda x: np.asarray(policy.predict(init["params"], init["norm"], x)[0]),
        seed,
    )
    if np.any(batch["native"][~batch["mask"]]):
        raise ValueError("inactive training binding")
    collected = time.monotonic()
    print("collected", batch["reward"].size, flush=True)
    np.savez_compressed(out / "rollout.npz", **batch)
    final, curve = fit(out, init, batch)
    if mixed.identical(
        init["params"]["net"]["encoder"], final["params"]["net"]["encoder"]
    ):
        raise ValueError("no policy encoder change")
    for step, run in [(0, init), (mixed.BATCHES, final)]:
        actor = policy.load(out, step)
        if not mixed.identical(
            actor, {"net": run["params"]["net"], "obs_norm": run["norm"][:2]}
        ):
            raise ValueError("actor export changed weights")
    frozen = out / f"ckpt/actor_{mixed.BATCHES:06d}.npz"
    frozen_hash = sha(frozen)
    trained = time.monotonic()
    evaluation = evaluate(out, rows)
    if sha(frozen) != frozen_hash:
        raise ValueError("actor changed on evaluation")
    exposed = []
    for i, lane in enumerate(lanes):
        exposed.append(
            {
                "seed": lane.seed,
                "size": SIZES[lane.task],
                "active": lane.active,
                "steps": len(batch["reward"]),
                "episodes": int((batch["age"][:, i] == 0).sum()),
                "reward": float(batch["reward"][:, i].sum(dtype=float)),
                "wins": int((batch["event"][:, i] == 1).sum()),
                "failures": int((batch["event"][:, i] == -1).sum()),
            }
        )
    report = {
        "method": "shared symbolic entity PPO",
        "backend": "mujoco_cpu",
        "jax": jax.__version__,
        "mujoco": mujoco.__version__,
        "base_index": INDEX,
        "train_per_size": TRAIN,
        "dev_per_size": DEV,
        "uniform": True,
        "control_seed": seed,
        "shuffle_seed": seed + 1,
        "network_seeds": [seed_for("s", "train", INDEX + i, "network") for i in (0, 1)],
        "actor_parameters": sum(
            a.size for a in jax.tree.leaves(final["params"]["net"])
        ),
        "training_scenes": exposed,
        "decisions": int(batch["reward"].size),
        "frozen_sha256": frozen_hash,
        "training_horizon": mixed.CAP,
        "development_horizon": WINDOW,
        "epochs": 1,
        "curve": curve,
        "development": evaluation,
        "setup_seconds": ready - start,
        "collection_seconds": collected - ready,
        "training_seconds": trained - start,
        "worker_seconds": time.monotonic() - start,
        "resources": mixed.cgroup(),
        "sources": {
            name: sha(name)
            for name in (
                "playgrad/entity_epoch.py",
                "playgrad/entity_policy.py",
                "scripts/entity_epoch.py",
                "playgrad/observations.py",
                "playgrad/_kinetix_features.py",
                "playgrad/mixed.py",
                "playgrad/ppo.py",
                "playgrad/levels.py",
                "playgrad/procedural/worker.py",
                "playgrad/procedural/partition.py",
                "locks/inventory.json",
            )
        },
        "artifacts": {
            str(p.relative_to(out)): sha(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }
    write(out / "evaluation.json", report)
    print("evaluated", evaluation["metrics"]["all"], flush=True)


def replay(out):
    report = read(out / "evaluation.json")
    for path, h in report["artifacts"].items():
        if sha(out / path) != h:
            raise ValueError("artifact changed " + path)
    rows = json.loads(gzip.decompress((out / "scenes.json.gz").read_bytes()))
    # Preserve the original score as an immutable record of the training build.
    corrected = out / "corrected.json"
    if (
        corrected.exists()
        and sha("playgrad/levels.py") != report["sources"]["playgrad/levels.py"]
    ):
        report = read(corrected)
        if report["training_sha256"] != sha(out / "evaluation.json"):
            raise ValueError("corrected scores belong to another run")
    if evaluate(out, rows) != report["development"]:
        raise ValueError("development replay mismatch")
    return len(report["development"]["episodes"])
