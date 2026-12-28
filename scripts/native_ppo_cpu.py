"""Optional local first-update rehearsal. Uses scalar CPU MuJoCo, never CUDA."""

import argparse
import sys
from pathlib import Path


def rehearse(target, level):
    sys.path.append("/work/.venv-kinetix/lib/python3.12/site-packages")
    from unittest.mock import patch

    import jax
    import numpy as np

    from playgrad import native_ppo_bridge as b
    from playgrad.engine import State, batch_reset
    from reference.kinetix_family_update import run

    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU fixture only")

    class CpuOnly:
        def __init__(self, model, scene, reset):
            self.level = b.transfer.EngineTask.level(level)
            if self.level.scene != scene or self.level.reset() != reset:
                raise ValueError("Wrong first-update fixture")
            self.initial = reset

        def reset(self, n):
            return batch_reset(self.initial, n)

        def step(self, state, actions):
            return jax.pure_callback(
                self.batch,
                jax.tree.map(jax.ShapeDtypeStruct.like, state),
                state,
                actions,
            )

        def batch(self, state, actions):
            data = []
            rows = jax.tree.map(np.asarray, state)._asdict()
            for i, action in enumerate(np.asarray(actions)):
                s = dict(self.initial)
                s.update({k: x[i].tolist() for k, x in rows.items()})
                data.append(self.level.step(s, action))
            return State(
                *(np.asarray([s[k] for s in data], v.dtype) for k, v in rows.items())
            )

    with patch.object(b.transfer, "Engine", CpuOnly):
        learner = b.native_ppo(level)
    update, state = learner.initialize()
    with b.flax_trace_api():
        run(update, state, learner.config, target, source="cpu_mujoco_fixture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    from scripts.kinetix_family_ppo import LEVELS
    parser.add_argument("--task", choices=LEVELS, default=LEVELS[0])
    args = parser.parse_args()
    out = args.target
    out.mkdir(parents=True, exist_ok=False)
    (out / "CPU_FIXTURE.txt").write_text(
        "CPU MuJoCo rehearsal only. No NablaEngine or GPU trajectory.\n"
    )
    rehearse(out, args.task)
