"""Closed-loop PlayGrad stepping for a batch of Kinetix multi-discrete policies."""

import mujoco as mj
import numpy as np

from playgrad.levels import Level
from playgrad.physics import event


from playgrad.observations import observation_pairs


def decode(categories):
    """Binding values in Kinetix convert_multi_discrete_actions order."""
    a = np.asarray(categories)
    if a.shape[-1] != 6 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError("Expected six multi-discrete actions")
    if np.any(a < 0) or np.any(a >= [3, 3, 3, 3, 2, 2]):
        raise ValueError("Multi-discrete action out of range")
    return np.array([0., 1., -1.])[a]


class Attempts:
    """Reuse independent MuJoCo data. Keep the last substep's physical contacts."""

    def __init__(self, name, count, horizon, max_polygons):
        self.level = level = Level(name)
        self.rows = [mj.MjData(level.model) for _ in range(count)]
        reset = level.reset()
        if horizon != level.params["max_timesteps"]:
            raise ValueError("Mismatched episode length")
        self.q = np.tile(reset["q"], (count, 1))
        self.v = np.tile(reset["v"], (count, 1))
        self.result = np.zeros(count, dtype=int)
        self.length = np.zeros(count, dtype=int)
        self.horizon = horizon
        npoly = len(level.scene["env_state"]["polygon"])
        self.idx = {i:i if i < npoly else i-npoly+max_polygons for i in level.shape_ids}
        self.moving = [self.idx[i] for i in level.slots]
        self.extra = list(observation_pairs(level))
        self.first = reset
        self.max_error = 0.

    def place(self, body):
        body[:, self.moving, :3] = self.q.reshape(len(body), -1, 3)
        body[:, self.moving, 3:] = self.v.reshape(len(body), -1, 3)

    def advance(self, command, mask):
        active = np.flatnonzero((self.result == 0) & (self.length < self.horizon))
        if not len(active):
            return
        level = self.level
        self.length[active] += 1
        for tick in range(level.fixed["frame_skip"]):
            forces = level.controls(self.q, self.v, command)
            for i in active:
                d = self.rows[i]
                d.qpos[:], d.qvel[:], d.ctrl[:] = self.q[i], self.v[i], forces[i]
                mj.mj_step(level.model, d)
                if d.warning.number.any():
                    raise FloatingPointError("MuJoCo warning")
                self.q[i], self.v[i] = d.qpos, d.qvel
                if tick == level.fixed["frame_skip"]-1:
                    # mj_step leaves geom_xpos at this substep's collision query.
                    for ga, gb, a, b, mixed in self.extra:
                        distance = mj.mj_geomDistance(level.model, d, ga, gb, .1, None)
                        if distance < 0 or (mixed and distance == 0):
                            mask[i, self.idx[a], self.idx[b]] = mask[i, self.idx[b], self.idx[a]] = True
                if not d.ncon:
                    continue
                pairs = {(level.shape_ids[c.geom[0]], level.shape_ids[c.geom[1]])
                         for c in d.contact if c.dist <= 0}
                if not self.result[i]:
                    self.result[i] = event((level.bodies[a]["role"], level.bodies[b]["role"]) for a, b in pairs)
                if tick == level.fixed["frame_skip"]-1:
                    for a, b in pairs:
                        mask[i, self.idx[a], self.idx[b]] = mask[i, self.idx[b], self.idx[a]] = True
            self.q, self.v = level.clip(self.q, self.v)
        if not np.isfinite(self.q).all() or not np.isfinite(self.v).all():
            raise FloatingPointError("Non-finite port state")
        # Check one complete scalar episode per level alongside the batched evaluator.
        if self.first is not None:
            step = level.step(self.first, command[0])
            if self.result[0] != step["event"] or self.length[0] != step["step"]:
                raise ValueError("Batched outcome drift")
            error = max(abs(step["q"]-self.q[0]).max(), abs(step["v"]-self.v[0]).max())
            self.max_error = max(self.max_error, float(error))
            if error > 1e-5:
                raise ValueError("Batched dynamics drift")
            self.first = None if step["terminated"] or step["truncated"] else step
