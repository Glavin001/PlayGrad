"""Train one Kinetix model in a bounded GPU worker, or score a reloaded actor.

python scripts/family_train.py runs/families/s/h2_one_wheel_car 90 RUN
python scripts/family_train.py runs/families/s/h2_one_wheel_car 90 RUN --evaluate --backend nabla_cuda
"""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.cli.train import main as learn
from nablapo.core import checkpoint
from nablapo.core.tree import tree_where
from nablapo.tasks import registry

from playgrad.engine import batch_reset
from playgrad.families import digest
from playgrad.family_task import FamilyTask, commands, family_engine, features, load_family, velocities
from playgrad.files import read, sha, write
from playgrad.inference import load


def check(out, update, method="nablapo"):
    for marker in ("HALTED", "DIVERGED"):
        if (out / marker).exists():
            raise FloatingPointError(f"{marker} at {(out / marker).read_text()}")
    path = out / f"ckpt/full_{update:06d}.npz"
    data, meta = checkpoint.read(path)
    expected = {"actor", "critic", "opt_actor", "opt_critic", "cnorm"}
    if method == "nablapo":
        expected.add("opt_targets")
    if meta["update"] != update or not expected <= set(checkpoint.names(data)):
        raise ValueError(f"Incomplete {method} checkpoint")
    if not all(np.isfinite(v).all() for v in data.values()):
        raise FloatingPointError("Nonfinite learner checkpoint")
    return path


def train(package, seed, out, updates=64, *, restore_test=False, method="nablapo", dense=False, planar=False):
    if method not in ("nablapo", "shac") or (dense and restore_test):
        raise ValueError("Dense archives require one uninterrupted learner")
    if updates != 1 and (updates < 2 or updates % 2):
        raise ValueError("Use one smoke update or two equal training segments")
    if FamilyTask.name not in registry.names():
        registry.register(FamilyTask.name, FamilyTask)
    level, _, _, info = load_family(package, planar)
    if not info["active"] or not level.goal_pairs:
        raise ValueError("Model needs active controls and a goal pair")
    start = time.monotonic()
    mid = max(1, updates // 2) if restore_test else updates
    interval = 1 if dense else (mid if restore_test else max(1, updates // 4))
    learn(
        [
            "configs/shac.toml" if method == "shac" else "configs/small.toml",
            "--out",
            str(out),
            "--set",
            f"task.family={FamilyTask.name}",
            f"task.env={json.dumps(level.level_id)}",
            f"task.package={json.dumps(str(package))}",
            *(["task.planar=true"] if planar else []),
            f"run.seed={seed}",
            f"run.updates={mid}",
            f"run.ckpt_every={interval}",
            "run.log_every=1",
            f"run.full_ckpt_every={mid}",
            "learner.num_envs=32",
            "learner.window.horizon=4",
            f"learner.window.max_episode_steps={level.params['max_timesteps']}",
            "learner.targets.batch=128",
            "learner.window.remat=true",
            "learner.window.cot_clip=3.0",
        ]
    )
    path = check(out, mid, method)
    if mid < updates:
        record = {
            "update": mid,
            "checkpoint_sha256": sha(path),
            "final_update": updates,
            "scope": "NablaPO learner restore with fresh worlds in one supervised process",
        }
        learn(["--out", str(out), "--resume", str(path), "--set", f"run.updates={updates}"])
        check(out, updates, method)
        write(out / "resume.json", record)
    before, _ = checkpoint.read(out / "ckpt/actor_000000.npz")
    after, _ = checkpoint.read(out / f"ckpt/actor_{updates:06d}.npz")
    change = float(
        np.sqrt(sum(np.sum((v - before[k]) ** 2) for k, v in after.items() if "obs_norm" not in k))
    )
    if not np.isfinite(change) or change == 0:
        raise RuntimeError("Actor did not receive a finite nonzero update")
    logs = [json.loads(line) for line in (out/"log.jsonl").read_text().splitlines()]
    if len(logs)!=updates or logs[-1]["env_steps"]!=32*4*updates:
        raise ValueError("Incomplete family update log")
    report = {
        "method": method,
        "level": level.level_id,
        "active": info["active"],
        "updates": updates,
        "seed": seed,
        "transitions": 32 * 4 * updates,
        "actor_change": change,
        "train_seconds": time.monotonic() - start,
        "scene_sha256": info["scene_sha256"],
        "xml_sha256": info["xml_sha256"],
        "training_resets": 128,
        "reset_pool_sha256": digest(velocities(level).tolist()),
        "objective": "kinetix_native",
        "uninterrupted": not restore_test,
        "episode_starts": sum(len(log["task"]["starts"]) for log in logs),
        "checkpoints": list(range(0,updates,interval))+[updates],
    }
    if planar:
        record = json.loads((out / "run.jsonl").read_text().splitlines()[-1])
        physics = record["task"]["physics"]
        if physics["model_sha256"] != info["xml_sha256"]:
            raise ValueError("Unexpected planar training model")
        report.update(backend=physics["backend"], source_xml_sha256=info["source_xml_sha256"],
                      library_signature=info["library_signature"], reset_sha256=info["reset_sha256"])
    write(out / "training.json", report)
    return report


def replay(level, bindings, policy, v0, advance=None, reset=None):
    # A single six-channel command is recomputed at every decision. Stop each
    # trajectory on its first native event or time limit, including action logs.
    n = len(v0)
    states = [dict(level.reset(), v=v.tolist()) for v in v0]
    if advance is not None:
        batch = reset(n) if reset is not None else batch_reset(level.reset(), n)
        batch = batch._replace(v=jnp.float32(v0))
    rows = [{"v0": s["v"], "actions": [], "score": 0.0, "event": 0} for s in states]
    live = np.ones(n, bool)
    for _ in range(level.params["max_timesteps"]):
        if advance is None:
            q, v = (np.asarray([s[k] for s in states]) for k in ("q", "v"))
        else:
            q, v = map(np.asarray, (batch.q, batch.v))
        actions = commands(policy(features(level, q, v)), bindings)
        if advance is not None:
            batch = advance(batch, jnp.asarray(actions))
            totals, events = map(np.asarray, (batch.score, batch.event))
        for i in np.flatnonzero(live):
            row = rows[i]
            row["actions"].append(actions[i].tolist())
            if advance is None:
                s = states[i] = level.step(states[i], actions[i])
                row.update(score=s["score"], event=s["event"])
            else:
                row.update(score=float(totals[i]), event=int(events[i]))
            live[i] = not row["event"]
        if not live.any():
            break
    for row in rows:
        row.update(terminated=bool(row["event"]), truncated=not row["event"])
    return rows


def evaluate(package, seed, out, backend):
    planar = backend in ("nabla_cuda_planar", "mujoco_cpu_planar")
    level, case, _, info = load_family(package, planar)
    trained = read(out / "training.json")
    if (
        trained["seed"] != seed
        or trained["level"] != level.level_id
        or any(trained[k] != info[k] for k in ("scene_sha256", "xml_sha256", "active"))
        or (planar and any(trained.get(k) != info[k] for k in
                           ("source_xml_sha256", "library_signature", "reset_sha256")))
        or (not planar and "source_xml_sha256" in trained)
    ):
        raise ValueError("Training run and evaluation package differ")
    v0 = velocities(level, evaluation=True)
    results = {
        "level": level.level_id,
        "backend": backend,
        "active": info["active"],
        "evaluation_resets": "canonical then 32 independent initial velocity variants",
        "reset_sha256": digest(v0.tolist()),
    }
    if planar:
        results.update(xml_sha256=info["xml_sha256"], source_xml_sha256=info["source_xml_sha256"],
                       library_signature=info["library_signature"], training_backend=trained["backend"])
    advance = reset = None
    if backend in ("nabla_cuda", "nabla_cuda_planar"):
        from nablaengine import jax_ffi

        engine = family_engine(level, case, planar)
        if planar and engine.backend != backend:
            raise ValueError("Unexpected planar evaluation engine")
        reset = engine.reset
        jax_ffi.read_diagnostics(reset=True)

        @jax.jit
        def advance(state, actions):
            return tree_where(state.event != 0, state, engine.step(state, actions))
    elif backend not in ("mujoco_cpu", "mujoco_cpu_planar"):
        raise ValueError("Unknown physical backend")
    for label, update in (("initial", 0), ("trained", trained["updates"])):
        rows = replay(level, info["active"], load(out, update), v0, advance, reset)
        write(out / f"{backend}-{label}.json", rows)
        results[label] = {
            "trials": len(rows),
            "successes": sum(r["event"] == 1 for r in rows),
            "hazards": sum(r["event"] == -1 for r in rows),
            "timeouts": sum(r["truncated"] for r in rows),
            "canonical": rows[0]["event"],
            "steps": len(rows[0]["actions"]),
            "average_score": float(np.mean([r["score"] for r in rows])),
        }
    if advance is not None:
        results["diagnostics"] = jax_ffi.read_diagnostics(reset=True)
        results["cache_hit"] = not engine.info["built"]
    write(out / f"{backend}.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--restore-test", action="store_true", help="Separate restart diagnostic")
    parser.add_argument("--backend", choices=["nabla_cuda", "mujoco_cpu", "nabla_cuda_planar", "mujoco_cpu_planar"], default="nabla_cuda")
    args = parser.parse_args()
    if args.evaluate:
        print(evaluate(args.package, args.seed, args.out, args.backend))
    elif args.backend.endswith("_planar"):
        parser.error("Use scripts.family_dense or scripts.family_ppo with --planar for training")
    else:
        print(train(args.package, args.seed, args.out, args.updates, restore_test=args.restore_test))
