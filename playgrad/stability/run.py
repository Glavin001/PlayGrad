"""Train one clearly labelled ablation of the pinned learner on one Kinetix scene.

python -m playgrad.stability.run fp32-targets l/h4_cartpole OUT --seed 0 --updates 4880
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from playgrad.files import sha, write
from playgrad.stability import arms


def main(argv=None, extra=()):
    """extra: overrides for CPU plumbing tests. They are recorded with every other change."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=arms.ARMS)
    p.add_argument("scene")
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=4880)
    p.add_argument("--plain", action="store_true", help="no observer. Bit comparison with an observed run")
    a = p.parse_args(argv)
    patched = arms.install(a.arm, probes=not a.plain)
    from nablapo.config import resolve, write_record
    from nablapo.core.trainer import Trainer
    from nablapo.tasks import registry
    from playgrad.inputs import install
    from playgrad.transfer import resolved_transfer, overrides
    from scripts.official_nabla import CONFIG, ROOT

    base, _ = resolved_transfer(a.scene)  # also checks pinned sources and registers the task
    result = resolve(ROOT / CONFIG, [*overrides(a.scene), f"run.seed={a.seed}", f"run.updates={a.updates}",
                                     *arms.ARMS[a.arm].overrides, *extra])
    changed = {k: [base.values[k], v] for k, v in result.values.items() if base.values[k] != v}
    a.out.mkdir(parents=True)
    for d in ("dense", "snap"):
        (a.out / d).mkdir()
    write_record(result, a.out)
    install()
    trainer = Trainer(result.config, registry.get(result.config.task.family)(result.config.task), a.out)
    if trainer.task.name == "playgrad_kinetix_centered":
        import numpy as np
        np.save(a.out / "reference.npy", np.asarray(trainer.task.make_env().reference))  # the scorer needs it
    if not a.plain:
        from playgrad.stability.observe import Observer
        trainer.observer = Observer(a.out)
    start = time.monotonic()
    done = trainer.run()
    if not a.plain:
        trainer.observer.flush()
    final = a.out / f"ckpt/actor_{done:06d}.npz"  # missing after divergence
    report = dict(arm=a.arm, question=arms.ARMS[a.arm].question, scene=a.scene, seed=a.seed, updates=done,
                  observed=not a.plain, config_changes=json.loads(json.dumps(changed)),
                  patched={m: hashlib.sha256(t.encode()).hexdigest() for m, t in patched.items()},
                  completed=(a.out / "DONE").exists(), transitions_per_update=result.config.learner.num_envs
                  * result.config.learner.window.horizon, train_seconds=time.monotonic() - start,
                  final_actor=sha(final) if final.exists() else None)
    write(a.out / "arm.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
