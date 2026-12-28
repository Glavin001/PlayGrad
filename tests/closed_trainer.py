"""CPU wiring only. A test double runs the real training, snapshot and inference code."""
import sys
from pathlib import Path
import runpy
from unittest.mock import patch

import jax.numpy as jnp
from playgrad import gpu_task
from playgrad.files import read
from playgrad.inference import load


class Double:
    backend = "test_only"
    info = {"engine":"test_only"}
    def __init__(self, model, scene, reset):
        self.scene = scene

    def step(self, state, action):
        v = state.v.at[:, 0].add(-.1*action[:, 4])
        q = state.q + v*.03
        event = jnp.where(state.step==25, 1, 0)
        return state._replace(q=q, v=v, step=state.step+1, score=state.score+event, event=event)


if __name__ == "__main__":
    run = Path(sys.argv[-1])
    with patch.object(gpu_task, "require_cuda"), patch.object(gpu_task, "Engine", Double), \
         patch("nablaengine.jax_ffi.read_diagnostics", return_value={}):
        runpy.run_module("playgrad.train", run_name="__main__")
    assert read(run/"config.json")["values"]["learner.window.horizon"] == 4
    for update in ((0,1) if sys.argv[1] == "gpu-smoke" else (0,32,64)):
        print(update,load(run,update)([1.,2.,0.,0.]))
