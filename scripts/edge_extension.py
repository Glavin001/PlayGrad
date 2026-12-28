"""Exercise the registered CPU ball-edge task through the existing single-task PPO learner."""

import argparse
import sys
from pathlib import Path

from playgrad import supervisor


def worker(out):
    import shutil
    from dataclasses import asdict
    from tempfile import TemporaryDirectory

    import jax
    import numpy as np
    from nablapo.config import resolve
    from nablapo.tasks import registry

    from playgrad import edge_task, inference, level_epoch, mixed
    from playgrad.files import sha, write
    from playgrad.task_lane import TaskLane

    edge_task.register()
    cfg = resolve(
        Path("configs/small.toml"), ["task.family=playgrad_edge", "task.env=demo/ball_edge"]
    ).config.task
    task = registry.get(cfg.family)(cfg)
    built = task.build({"batch_sizes": (12,)})
    limit = built.record["episode_limit"]
    seed = 412763
    initial = mixed.initialize(seed)

    def collect(actor, training):
        count = built.space.n * (2 if training else 1)
        keys = jax.random.split(jax.random.PRNGKey(seed), count)
        lanes = [TaskLane(built.env, i % built.space.n, k) for i, k in enumerate(keys)]
        batch = mixed.collect(lanes, limit, actor, seed + 1 if training else None)
        if not (
            np.array_equal(batch["reward"], batch["event"])
            and not batch["terminated"].any()
            and batch["truncated"][-1].all()
            and not batch["truncated"][:-1].any()
        ):
            raise ValueError("Native reward or episode boundary mismatch")
        return batch

    batch = collect(lambda x: np.asarray(mixed.predict(initial["params"], initial["norm"], x)[0]), True)
    data, order = level_epoch.batch_for_level(initial, batch, seed + 2)
    spec = {
        "task": cfg.env,
        "family": cfg.family,
        "network": asdict(mixed.SPEC),
        "history": [asdict(s) for s in built.env.obs.history],
        "action": "first latent clipped to [-1,1]",
    }
    ckpt = Path(f"ckpt/actor_{mixed.BATCHES:06d}.npz")
    with TemporaryDirectory() as temp:
        work = Path(temp)
        (work / "ckpt").mkdir()
        write(work / "policy_spec.json", spec)
        final, curve = mixed.fit(work, initial, data, order)
        before = collect(inference.load(work, 0, raw=True), False)
        (out / "ckpt").mkdir()
        shutil.copyfile(work / ckpt, out / ckpt)
    write(out / "policy_spec.json", spec)
    exported = inference.load(out, mixed.BATCHES, raw=True)
    x = batch["obs"]
    predicted = np.asarray(mixed.predict(final["params"], final["norm"], x)[0])
    error = float(np.max(np.abs(predicted - exported(x))))
    changed = not mixed.identical(initial["params"]["net"], final["params"]["net"])
    if not error <= 1e-4 or not changed or not any(r["actor_gradient_norm"] > 0 for r in curve):
        raise RuntimeError("Actor export mismatch or inactive update")
    after = collect(exported, False)
    second = collect(inference.load(out, mixed.BATCHES, raw=True), False)
    if any(not np.array_equal(second[k], v) for k, v in after.items()):
        raise RuntimeError("Frozen actor replay mismatch")
    report = {
        "task": cfg.env,
        "family": cfg.family,
        "build": built.record,
        "seed": seed,
        "method": "mixed state PPO, one epoch",
        "updates": curve,
        "training_steps": int(batch["reward"].size),
        "training_return": float(batch["reward"].sum()),
        "initial_returns": before["reward"].sum(0).tolist(),
        "final_returns": after["reward"].sum(0).tolist(),
        "actor_sha256": sha(out / ckpt),
        "actor_changed": changed,
        "export_error": error,
        "exact_replay": True,
        "sources": {
            p: sha(p)
            for p in (
                "playgrad/edge.py",
                "playgrad/edge_task.py",
                "playgrad/task_lane.py",
                "playgrad/mixed.py",
                "playgrad/level_epoch.py",
                "playgrad/ppo.py",
                "scripts/edge_extension.py",
            )
        },
    }
    write(out / "evaluation.json", report)
    print(report["task"], report["training_steps"], report["initial_returns"], report["final_returns"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.out)
    else:
        supervisor.run([sys.executable, __file__, "--worker", "--out", str(args.out)], args.out, 180)
