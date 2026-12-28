"""Batched planar constraints and NablaEngine free motion, with native scoring."""
from collections import namedtuple

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.engine import State, batch_reset, require_cuda
from playgrad.planar import solve

PlanarState = namedtuple("PlanarState", (*State._fields, "joint_impulses", "contact_impulses"))


class PlanarStepper:
    """Inject a batched, single-substep MJCF integrator. No implicit fallback."""

    def __init__(self, level, integrate):
        self.level = level
        self.scene = level.scene
        self.initial = level.reset()
        self.integrate = integrate
        self.products = jnp.asarray(np.array([b["role"] for b in level.bodies])[level.pairs].prod(axis=-1))

    def reset(self, n):
        state = batch_reset(self.initial, n)
        return PlanarState(*state, *(jnp.repeat(jnp.float32(self.initial[key])[None], n, axis=0)
                                     for key in ("joint_impulses", "contact_impulses")))

    def step(self, state, action):
        return self.trace_step(state, action)[0]

    def trace_step(self, state, action):
        level = self.level
        n, dof = state.q.shape
        if action.shape != (n, 6):
            raise ValueError("Expected six controls per world")
        q, v, warm = state[:3]
        jc, cc = state.joint_impulses, state.contact_impulses
        result, distance = jnp.zeros_like(state.event), state.distance
        ids = level.ids
        def pack(fixed, moving):
            base = jnp.broadcast_to(jnp.asarray(fixed), (n, *fixed.shape))
            return base.at[:, ids].set(moving.reshape(n, -1, 3))

        tape = []
        for _ in range(level.fixed["frame_skip"]):
            ctrl = level.controls(q, v, action, jnp)
            qf, vf, warm = self.integrate(q, v, warm, ctrl)
            dq, speeds, jc, cc, active = jax.vmap(self.solve, in_axes=(None, 0, 0, 0, 0, 0))(
                level.device_layout, pack(level.pose, q), pack(level.speed, v), pack(level.speed, vf), jc, cc)
            q, v = level.clip(qf+dq[:, ids].reshape(n, dof), speeds[:, ids].reshape(n, dof), jnp)
            hit = jnp.where(active, self.products, 0)
            event = jnp.where((hit == 3).any(-1), -1, (hit == 2).any(-1).astype(jnp.int32))
            distance = jnp.where(result == 0, level.distance(q, jnp), distance)
            result = jnp.where(result == 0, event, result)
            tape.append(active)
        step = state.step + 1
        _, _, reward, distance = level.outcome(step, result, state.distance, distance, jnp)
        return (PlanarState(q, v, warm, distance, step, result, reward, state.score+reward, jc, cc),
                jnp.stack(tape, axis=1))

    solve = staticmethod(solve)

    def specialize(self):
        """Bind the fixed scene before tracing. Leave the unmodified solver as the default."""
        from copy import copy
        from playgrad.planar_static import make_solver

        result = copy(self)
        result.solve = make_solver(self.level)
        result.backend = getattr(type(self), "backend", "cpu_free_step_numerical_diagnostic") + "_static"
        return result


class PlanarEngine(PlanarStepper):
    backend = "nabla_cuda_planar"

    def __init__(self, level):
        require_cuda()
        from nablaengine import jax_ffi
        self.model = level.model
        if self.model.npair or self.model.neq or self.model.ntendon:
            raise ValueError("Use the free-motion model only, to avoid duplicate impulses")
        self.info = jax_ffi.init(model=self.model, foot_pairs=[])
        step = jax_ffi.make_step(iterations=int(self.model.opt.iterations), substeps=1, contacts=False)

        def integrate(q, v, warm, ctrl):
            n = len(q)
            return step(q, v, warm, ctrl, jnp.ones(n, q.dtype),
                        jnp.zeros((n, self.info["com_words"]), q.dtype))

        super().__init__(level, integrate)
