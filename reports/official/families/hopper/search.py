"""Bounded open-loop feasibility search, never consulting the other simulator."""

from itertools import product

import numpy as np

COMMANDS = np.pad(np.asarray(list(product((-1, 0, 1), repeat=3)), np.float32), ((0,0),(0,3)))
WIDTH = len(COMMANDS)
HOLD = 8


def cpu_expand(level):
    states = [level.reset()]

    def expand(parents):
        nonlocal states
        children = []
        for p, cmd in zip(parents, np.tile(COMMANDS, (WIDTH, 1)), strict=True):
            state = states[p]
            for _ in range(HOLD):
                state = level.step(state, cmd)
                if state["event"]:
                    break
            children.append(state)
        states = children
        return tuple(np.asarray([s[k] for s in children]) for k in ("q", "event", "step"))

    return expand


def device_expand(engine):
    import jax
    import jax.numpy as jnp

    states = engine.reset(WIDTH**2)
    cmds = jnp.tile(jnp.asarray(COMMANDS), (WIDTH, 1))

    @jax.jit
    def branch(states, parents):
        current = jax.tree.map(lambda x: x[parents], states)

        def decision(_, state):
            # Discard each branch at its first terminal event and feed reset
            # states into the CUDA call for all inactive rows.
            def select(active, other):
                def where(a, b):
                    live = (state.event == 0).reshape((-1,) + (1,) * (a.ndim - 1))
                    return jnp.where(live, a, b)
                return jax.tree.map(where, active, other)
            data = select(state, engine.reset(WIDTH**2))
            return select(engine.step(data, cmds), state)

        return jax.lax.fori_loop(0, HOLD, decision, current)

    def expand(parents):
        nonlocal states
        states = branch(states, jnp.asarray(parents, jnp.int32))
        return jax.device_get((states.q, states.event, states.step))

    return expand


def search(expand):
    # One representative per final pulse. Keep both the foot and torso
    # advancing, so a forward fall cannot by itself dominate survival.
    saved = np.zeros(WIDTH, int)
    paths = [[]]
    log = []
    for block in range(256 // HOLD):
        parents = np.repeat(saved, WIDTH)
        q, event, steps = expand(parents)
        if not np.isfinite(q).all() or q.shape != (WIDTH**2, 12):
            raise ValueError("invalid Hopper branch state")
        paths = [paths[p] + [i % WIDTH] for i, p in enumerate(parents)]
        won = np.flatnonzero(event == 1)
        live = event == 0
        log.append(dict(end=(block+1)*HOLD, goals=len(won), live=int(live.sum()),
                        max_torso_x=float(q[:, 0].max())))
        if len(won):
            i = won[np.argmin(steps[won])]
            controls = np.repeat(COMMANDS[paths[i]], HOLD, 0)
            return controls[:steps[i]], log
        if not live.any():
            break
        progress = np.where(live, np.minimum(q[:, 0], q[:, 9]), -np.inf)
        best = progress.reshape(WIDTH, WIDTH).argmax(axis=0) * WIDTH + np.arange(WIDTH)
        saved = np.where(live[best], best, progress.argmax())
    return None, log
