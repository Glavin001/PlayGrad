"""Quick checks for the pulse search, terminal masking and direct replay."""
from pathlib import Path
from tempfile import TemporaryDirectory

import jax.numpy as jnp
import numpy as np

from device import TASK, replay
from playgrad.engine import batch_reset
from playgrad.levels import Level
from scripts.boundary_replay import local_stepper
from search import WIDTH, device_expand, search


class TerminalDouble:
    """Only a shape/terminal test for the JAX branch logic. No physics."""

    def reset(self, n):
        return batch_reset(Level(TASK).reset(), n)

    def step(self, state, action):
        k = state.step + 1
        event = jnp.where((k == 3) & (action[:,0] > 0), 1, 0)
        return state._replace(q=state.q + 1, step=k, event=event)


def check():
    branch = device_expand(TerminalDouble())
    actions, log = search(branch)
    assert len(actions) == 3 and (actions[:,0] == 1).all()
    assert len(log) == 1 and log[0]["goals"] == WIDTH**2 // 3
    level = Level(TASK)
    with TemporaryDirectory() as d, np.load(Path(__file__).with_name("witness.npz")) as f:
        commands = f["actions"]
        result, tape = replay(level, local_stepper(level, 1)[0], commands, Path(d), "fixed")
        assert result["event"] == "hazard" and result["steps"] == 49
        np.testing.assert_array_equal(tape["events"], [0]*48 + [-1])
        np.testing.assert_array_equal(tape["actions"], commands[:49])
        assert tape["rewards"][-1] < -0.9
        assert np.isclose(result["score"], -0.98731504767)


if __name__ == "__main__":
    check()
