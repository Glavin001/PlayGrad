from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
from scripts.bench_eval import BenchRun
from scripts.gpu_worker import check_actor
from nablapo.tasks.bench.task import BenchTask
from nablapo.nets import actor


def test_restored_control():
    root = Path("reports/modal/h4-control-002/control")
    check_actor(root, 32)
    with patch.object(BenchTask, "evaluator") as evaluator:
        run = BenchRun(root)
        # Exercise the upstream checkpoint restore and provenance on CPU.
        def apply(params):
            y = actor.make(run.spec)[0](params,jnp.ones((2,17)),jnp.empty((2,0)))
            return dict(output=float(y.sum()))
        evaluator.return_value.evaluate.side_effect = apply
        scores = [run.evaluate(root/f"ckpt/actor_{i:06d}.npz") for i in (0,32)]
        assert scores[0]["output"] != scores[1]["output"]
        assert scores[-1]["provenance"]["simulator"]=="nablaengine"
        assert run.protocol["envs"] == 128
