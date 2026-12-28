"""Capture real CPU Kinetix frames and aligned poses, including forced visual probes."""

import sys
import time
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax2d.engine import recompute_global_joint_positions
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType, PixelObservations
from kinetix.render.renderer_pixels import make_render_pixels
from kinetix.util.saving import load_from_json_file

from playgrad.files import read


@lru_cache(maxsize=6)
def tools(fixed, params):
    env = make_kinetix_env(
        ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False
    )

    @jax.jit
    def advance(state):
        _, next_state, _, done, _ = env.step(
            jax.random.PRNGKey(0), state, jnp.float32([0.6, -0.8, 0.3, -1.0, 0.45, 1.0]), params
        )
        return next_state, done

    @jax.jit
    def move(state, p, c):
        state = state.replace(
            polygon=state.polygon.replace(position=p), circle=state.circle.replace(position=c)
        )
        return recompute_global_joint_positions(state, fixed)

    return (
        advance,
        move,
        jax.jit(make_render_pixels(params, fixed.replace(downscale=1))),
        jax.jit(PixelObservations(params, fixed).get_obs),
    )


def probes(initial, fixed, advance, move):
    yield "reset", initial
    current = initial
    for step in range(1, 9):
        current, done = advance(current)
        if step == 1 or done or step == 8:
            yield "step" + str(step), current
        if done:
            break

    # Place the dynamic member of the player / goal pair directly on the
    # other role, then halfway outside the viewport. These isolate visibility
    # and draw order without running a solver on a penetrated configuration.
    roles = np.r_[initial.polygon_shape_roles, initial.circle_shape_roles]
    mobile = np.r_[initial.polygon.inverse_mass, initial.circle.inverse_mass] > 0
    active = np.r_[initial.polygon.active, initial.circle.active]
    source = np.flatnonzero(active & mobile & np.isin(roles, [1, 2]))[0]
    other = np.flatnonzero(active & (roles == 3 - roles[source]))[0]
    poses = np.r_[initial.polygon.position, initial.circle.position]
    for case, position in [("overlap", poses[other]), ("clip", [0.0, 2.5])]:
        p = poses.copy()
        p[source] = position
        yield case, move(initial, p[: fixed.num_polygons], p[fixed.num_polygons :])


def capture(dest, level):
    state, fixed, params = load_from_json_file(level)
    advance, move, full, rl = tools(fixed, params)
    folder = dest / level
    folder.mkdir(parents=True, exist_ok=False)
    for case, s in probes(state, fixed, advance, move):
        rgb = np.rint(np.asarray(full(s))).astype(np.uint8).transpose(1, 0, 2)[::-1]
        pixels = rl(s)
        pose = np.column_stack(
            (np.r_[s.polygon.position, s.circle.position], np.r_[s.polygon.rotation, s.circle.rotation])
        )
        velocity = np.column_stack(
            (
                np.r_[s.polygon.velocity, s.circle.velocity],
                np.r_[s.polygon.angular_velocity, s.circle.angular_velocity],
            )
        )
        np.savez_compressed(
            folder / f"{case}.npz",
            pose=pose,
            velocity=velocity,
            rgb=rgb,
            image=pixels.image,
            global_info=pixels.global_info,
            step=s.timestep,
            seconds=int(s.timestep) * fixed.frame_skip * params.dt,
        )


if __name__ == "__main__":
    begin = time.monotonic()
    for i, name in enumerate(read("locks/inventory.json")["kinetix"], 1):
        capture(Path(sys.argv[1]), name)
        if i == 1 or i % 10 == 0 or i == 74:
            print(i, name, round(time.monotonic() - begin, 1), tools.cache_info(), flush=True)
