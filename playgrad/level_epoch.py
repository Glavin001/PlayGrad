"""Development-only PPO on an explicitly chosen Kinetix layout.

These single-scene checks cannot contribute to held-out evaluation or training
a generalist. They reuse the mixed actor, control masks and CPU rollout code.
"""

import shutil
import tempfile
import time
from copy import copy
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import jax
import numpy as np

from playgrad import inference, mixed, ppo, runtime
from playgrad.families import digest, inputs
from playgrad.family_task import commands
from playgrad.files import read, sha, write

TASKS = tuple("kinetix/" + level for level in read("locks/inventory.json")["kinetix"])
LANES = 8
METHOD = "single_scene_ppo"
SCOPE = "In-sample CPU recipe check. No held-out, transfer, gradient-through-physics or learning-speed claims."


def _path(root, task):
    if task not in TASKS:
        raise ValueError(task)
    root = Path(root)
    return root if (root / "policy_spec.json").is_file() else root / task


def _metadata(task, level):
    return {
        "network": asdict(mixed.SPEC),
        "method": METHOD,
        "task": task,
        "active": inputs(level)[0],
        "scene_sha256": digest(level.scene),
        "model_sha256": digest(level.xml),
        "control": "Normalized motors and affine thrusters, zero at every unbound index",
    }


@lru_cache(maxsize=8)
def _policy(folder, task, update):
    spec = read(folder / "policy_spec.json")
    level = runtime.level(task)
    if digest(spec) != digest(_metadata(task, level)):
        raise ValueError("wrong level, policy shape or control bindings")
    world = mixed.World(0, 0, level)
    fn = inference.load(folder, update, raw=True)

    def decide(state):
        if state["terminated"] or state["truncated"]:
            raise ValueError("reset before obtaining another action")
        # Viewer requests can branch concurrently from the same cached actor.
        view = copy(world)
        view.state = state
        latent = fn(view.obs())
        return commands(latent[world.active], world.active).tolist()

    return decide


def action(run, task, state, update=mixed.BATCHES):
    """Load the task actor from a single-level run or the all-level panel."""
    return _policy(_path(run, task).resolve(), task, update)(state)


def episode(run, task, steps, update=mixed.BATCHES):
    level = runtime.level(task)
    s = level.reset()
    controls = []
    rewards = []
    contacts = 0
    for _ in range(steps):
        cmd = [0.0] * 6 if update is None else action(run, task, s, update)
        s = level.step(s, cmd)
        if not np.isfinite(
            np.r_[s["q"], s["v"], s["warm"], s["score"], s["distance"]]
        ).all():
            raise FloatingPointError("invalid episode state")
        controls.append(cmd)
        rewards.append(s["reward"])
        contacts += len(s["contacts"])
        if s["terminated"] or s["truncated"]:
            break
    if not np.isclose(sum(rewards), s["score"]):
        raise ValueError("score mismatch")
    return (
        {
            "steps": s["step"],
            "return": s["score"],
            "event": s["event"],
            "terminated": s["terminated"],
            "truncated": s["truncated"],
            "window_end": not (s["terminated"] or s["truncated"]),
            "contacts": contacts,
            "controls_sha256": digest(controls),
            "final_sha256": digest(s),
        },
        controls,
        rewards,
    )


def replay(root, task=None):
    """Read-only canonical replay, with strict same-backend hashes."""
    root = Path(root)
    report = read(root / "evaluation.json")
    entries = report["levels"] if "levels" in report else {report["task"]: report}
    selected = entries if task is None else [task]
    for name in selected:
        expected = entries[name]
        actor = _path(root, name) / f"ckpt/actor_{mixed.BATCHES:06d}.npz"
        if sha(actor) != expected["actor_sha256"]:
            raise ValueError(f"actor mismatch for {name}")
        result, _, _ = episode(root, name, expected["evaluation_horizon"])
        if result != expected["evaluation"]["trained"]:
            raise ValueError(f"replay mismatch for {name}")
    return {"replayed": len(selected), "method": METHOD}


def batch_for_level(initial, batch, seed):
    """One control stratum. Standardization and permutation cover every row once."""
    if not batch["mask"].any(-1).all():
        raise ValueError("expected a controllable layout")
    params, norm = initial["params"], initial["norm"]
    _, v = mixed.predict(params, norm, batch["obs"])
    _, after = mixed.predict(params, norm, batch["next_obs"])
    adv, target = ppo.gae(
        batch["reward"], v, after, batch["terminated"], batch["truncated"], 0.99, 0.95
    )
    logp = mixed.masked_logp(batch["sample"], batch["mean"], batch["mask"])
    data = {
        k: batch[k].reshape(-1, batch[k].shape[-1]) for k in ("obs", "sample", "mask")
    }
    data.update(
        adv=ppo.standardize(adv).ravel(), target=target.ravel(), old_logp=logp.ravel()
    )
    order = (
        np.random.default_rng(seed)
        .permutation(adv.size)
        .reshape(mixed.BATCHES, -1)
        .astype(np.int32)
    )
    mixed.finite(data)
    return jax.device_put(data), order


def train_one(out, task, seed, compact=False):
    if task not in TASKS or jax.default_backend() != "cpu":
        raise ValueError("expected a named Kinetix task and CPU backend")
    out = Path(out)
    start = time.monotonic()
    level = runtime.level(task)
    spec = _metadata(task, level)
    keys = np.random.SeedSequence(seed).generate_state(3).tolist()
    initial = mixed.initialize(keys[0])
    lanes = [mixed.World(0, 0, level) for _ in range(LANES)]
    batch = mixed.collect(
        lanes,
        mixed.CAP,
        lambda x: np.asarray(mixed.predict(initial["params"], initial["norm"], x)[0]),
        keys[1],
    )
    data, order = batch_for_level(initial, batch, keys[2])
    horizon = mixed.CAP if compact else level.params["max_timesteps"]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) if compact else out
        (work / "ckpt").mkdir(parents=True)
        write(work / "policy_spec.json", spec)
        final, curve = mixed.fit(work, initial, data, order)
        fit_seconds = time.monotonic() - start
        x = batch["obs"].reshape(-1, mixed.WIDTH)
        export = inference.load(work, mixed.BATCHES, raw=True)
        prediction = np.asarray(mixed.predict(final["params"], final["norm"], x)[0])
        error = float(np.abs(prediction - export(x)).max())
        if not error <= 1e-4:
            raise ValueError("export mismatch")
        evals = {}
        for name, step in (("idle", None), ("initial", 0), ("trained", mixed.BATCHES)):
            row, controls, rewards = episode(work, task, horizon, step)
            evals[name] = row
            if not compact:
                write(out / f"{name}.json", {"controls": controls, "rewards": rewards})
        actor = Path(f"ckpt/actor_{mixed.BATCHES:06d}.npz")
        if compact:
            (out / "ckpt").mkdir(parents=True)
            write(out / "policy_spec.json", spec)
            shutil.copyfile(work / actor, out / actor)
        else:
            np.savez_compressed(out / "rollout.npz", **batch)
    _policy.cache_clear()
    if episode(out, task, horizon)[0] != evals["trained"]:
        raise ValueError("trained actor failed independent reload")
    result = {
        "task": task,
        "method": METHOD,
        "scope": SCOPE,
        "active": spec["active"],
        "seed": seed,
        "network_control_shuffle_keys": keys,
        "actor_sha256": sha(out / actor),
        "backend": "mujoco_cpu",
        "training_decisions": int(batch["reward"].size),
        "training_reward": float(batch["reward"].sum(dtype=float)),
        "training_contacts": int(batch["contacts"].sum()),
        "training_terminals": int(batch["terminated"].sum()),
        "training_truncations": int(batch["truncated"].sum()),
        "training_slots": LANES,
        "training_horizon": mixed.CAP,
        "epochs": 1,
        "updates": mixed.BATCHES,
        "restored_at": mixed.BATCHES // 2,
        "restored_suffix_identical": True,
        "max_export_error": error,
        "actor_replay_equal": True,
        "evaluation_horizon": horizon,
        "evaluation": evals,
        "fit_seconds": fit_seconds,
        "elapsed_seconds": time.monotonic() - start,
    }
    if not compact:
        result.update(curve=curve, resources=mixed.cgroup(), sources=sources())
        write(out / "evaluation.json", result)
    print(
        task,
        "steps",
        result["training_decisions"],
        "time",
        round(result["elapsed_seconds"], 3),
        flush=True,
    )
    return result


def sources():
    return {
        path: sha(path)
        for path in (
            "playgrad/level_epoch.py",
            "scripts/level_epoch.py",
            "playgrad/levels.py",
            "playgrad/mixed.py",
            "playgrad/ppo.py",
            "playgrad/family_task.py",
            "playgrad/families.py",
            "locks/inventory.json",
        )
    }


def smoke(out, seed):
    levels, failed = {}, {}
    start = time.monotonic()
    for task in TASKS:
        try:
            levels[task] = train_one(out / task, task, seed, compact=True)
        except Exception as exc:  # noqa: BLE001 - report every failed game
            failed[task] = repr(exc)
    result = {
        "scope": SCOPE,
        "method": METHOD,
        "levels": levels,
        "failed": failed,
        "count": len(levels),
        "active_bindings": sum(len(row["active"]) for row in levels.values()),
        "training_decisions": sum(row["training_decisions"] for row in levels.values()),
        "elapsed_seconds": time.monotonic() - start,
        "resources": mixed.cgroup(),
        "sources": sources(),
    }
    write(out / "evaluation.json", result)
    if failed or len(levels) != 74:
        raise RuntimeError(f"level contract failures {failed}")
