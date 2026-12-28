"""Short-horizon actor-critic for H4 via NablaPO's direct actor update.

Run python -m playgrad.shac SEED OUT in the same bounded worker as the matched
methods. The worker then scores the reloaded actors with scripts/closed_eval.py.
With action targets disabled, the pinned trainer differentiates the discounted
window reward and critic bootstrap directly with respect to the actor, passing
through all ThrustControl decisions. It does one Adam step per window.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from nablapo.cli.train import main as learn
from nablapo.config import resolve
from nablapo.core import checkpoint
from nablapo.tasks import registry

from playgrad.files import sha, write
from playgrad.gpu_task import ThrustTask

CONFIG = Path("configs/shac.toml")


def config():
    if ThrustTask.name not in registry.names():
        registry.register(ThrustTask.name, ThrustTask)
    cfg = resolve(CONFIG, []).config
    if registry.get(cfg.task.family) is not ThrustTask or cfg.learner.targets.enabled:
        raise ValueError("SHAC needs the direct H4 actor update")
    return cfg


def check(out, update):
    for marker in ("HALTED", "DIVERGED"):
        if (out / marker).exists():
            raise FloatingPointError(f"SHAC {marker}: {(out / marker).read_text()}")
    path = out / f"ckpt/full_{update:06d}.npz"
    data, meta = checkpoint.read(path)
    names = set(checkpoint.names(data))
    if meta["update"] != update or not {"actor", "critic", "opt_actor", "opt_critic", "cnorm"} <= names:
        raise ValueError("Incomplete SHAC checkpoint")
    if "opt_targets" in names:
        raise ValueError("Unexpected action target regression")
    if not all(np.isfinite(a).all() for a in data.values()):
        raise FloatingPointError("Nonfinite SHAC checkpoint")
    return path


def train(seed, out, *, updates=None):
    cfg = config()
    out = Path(out)
    total = cfg.run.updates if updates is None else updates
    if total < 2 or total % 2:
        raise ValueError("Expected two equal training segments")
    mid = total // 2
    start = time.monotonic()
    learn(
        [
            str(CONFIG),
            "--out",
            str(out),
            "--set",
            f"run.seed={seed}",
            f"run.updates={mid}",
            f"run.ckpt_every={mid}",
            f"run.full_ckpt_every={mid}",
        ]
    )
    path = check(out, mid)
    # Native NablaPO restores parameters, optimizer and normalization but samples
    # fresh worlds on restart. It keeps only the most recent full checkpoint.
    record = {
        "update": mid,
        "checkpoint_sha256": sha(path),
        "final_update": total,
        "scope": "NablaPO learner restore with fresh worlds in one supervised process",
    }
    learn(["--out", str(out), "--resume", str(path), "--set", f"run.updates={total}"])
    check(out, total)
    write(out / "resume.json", record)
    logs = [json.loads(s) for s in (out / "log.jsonl").read_text().splitlines()]
    if [r["update"] for r in logs] != list(range(total)):
        raise RuntimeError("Incomplete SHAC training timeline")
    before, _ = checkpoint.read(out / f"ckpt/actor_{mid:06d}.npz")
    after, _ = checkpoint.read(out / f"ckpt/actor_{total:06d}.npz")
    change = float(
        np.sqrt(sum(np.sum((v - before[k]) ** 2) for k, v in after.items() if "obs_norm" not in k))
    )
    if not np.isfinite(change) or change == 0:
        raise RuntimeError("No finite SHAC actor update after resume")
    summary = {
        "method": "shac",
        "seed": seed,
        "updates": total,
        "resumed_at": mid,
        "transitions": logs[-1]["env_steps"],
        "actor_change_after_resume": change,
        "train_seconds": time.monotonic() - start,
        "max_gradient_norm": max(r["grad_norm"] for r in logs),
    }
    write(out / "training.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(train(args.seed, args.out))
