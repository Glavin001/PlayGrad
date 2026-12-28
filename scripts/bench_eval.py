"""NablaPO 0.1.1 BenchTask adapter for the library-oriented RunEvaluator."""
from pathlib import Path
import sys

import jax
from nablapo.config import resolve
from nablapo.core import checkpoint
from nablapo.core.trainer import jax_setup
from nablapo.eval.runner import RunEvaluator, load_protocol
from nablapo.nets import actor
from nablapo.tasks.bench.task import BenchTask

from playgrad.files import read, write


def restore_inputs(root):
    cfg = resolve(root/"config.resolved.toml").config
    if cfg.task.family != "bench" or cfg.task.env != "cheetah-run":
        raise ValueError("Expected cheetah control")
    # RunEvaluator otherwise asks for a motion library and defaults to an
    # encoder-decoder. BenchTask uses its own resets and has a saved MLP spec.
    spec = actor.ActorSpec(**read(root/"policy_spec.json")["network"])
    arrays, meta = checkpoint.read(root/"ckpt/actor_000032.npz")
    if meta["update"] != 32 or spec.family != "mlp":
        raise ValueError("Wrong checkpoint")
    params = checkpoint.restore(arrays,"actor",actor.init(jax.random.PRNGKey(0),spec))
    prediction = actor.make(spec)[0](params,jax.numpy.zeros((2,spec.hist_dim)),jax.numpy.zeros((2,0)))
    if not jax.numpy.isfinite(prediction).all() or prediction.shape != (2,spec.action_dim):
        raise ValueError("Corrupt restored policy")
    protocol = load_protocol("bench_nominal")
    protocol.setdefault("physics", "nablaengine")
    return cfg, spec, protocol


class BenchRun(RunEvaluator):
    def __init__(self, root):
        self.run = root
        self.cfg, self.spec, self.protocol = restore_inputs(root)
        self.task = BenchTask(self.cfg.task)
        self.ev = self.task.evaluator(self.protocol, {"actor_spec":self.spec})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    jax_setup()
    if "--cpu-check" in sys.argv:
        print(restore_inputs(root)[1:])
    else:
        runner = BenchRun(root)
        results = {str(i):runner.evaluate(root/f"ckpt/actor_{i:06d}.npz") for i in (0,32)}
        write(root/"eval_bench_nominal.json", dict(results=results,protocol=runner.protocol))
        print(results)
