"""Run original Kinetix in the isolated pinned reference environment."""
from functools import cache
from pathlib import Path
import sys
import time

from flax import struct
import jax
import jax.numpy as jnp
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.env_state import EnvState
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.util.saving import load_from_json_file
import numpy as np

from playgrad.files import read
from playgrad.physics import load
from scripts.kinetix_matrix_cases import SHORT, short, overlap


@struct.dataclass
class AuditState(EnvState):
    touched: bool = False


def bodies(s):
    def fields(b):
        return jnp.column_stack((b.position, b.rotation, b.velocity, b.angular_velocity))
    return jnp.concatenate((fields(s.polygon), fields(s.circle)))


@cache
def runner(fixed):
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT,
                           None, None, fixed, auto_reset=False)
    engine = env.physics_engine
    original_step = engine.step
    n = fixed.num_polygons

    # Observe physical overlaps in either substep. Skip disabled pairs, including
    # connected bodies, and pairs where neither body can move.
    def observed(state, params, actions):
        nxt, manifolds = original_step(state, params, actions)
        touches = state.touched
        moving = jnp.concatenate((state.polygon.inverse_mass, state.circle.inverse_mass)) > 0
        for contacts, pairs, offset in zip(manifolds,
                (engine.poly_poly_pairs, engine.circle_poly_pairs, engine.circle_circle_pairs),
                ((0, 0), (n, 0), (n, n)), strict=True):
            i, j = pairs[:, 0]+offset[0], pairs[:, 1]+offset[1]
            touches |= jnp.any(contacts.active & state.collision_matrix[i, j] & (moving[i] | moving[j]))
        return nxt.replace(touched=touches), manifolds

    engine.step = observed

    def episode(s, actions, params):
        def step(carry, action):
            state, ended = carry
            state = state.replace(touched=False)
            command = env.action_type.process_action(action, state, fixed)
            _, nxt, reward, done, info = env.step(jax.random.PRNGKey(0), state, action, params)
            frozen = jax.tree.map(lambda a, b: jnp.where(ended, a, b), state, nxt)
            return (frozen, ended | done), dict(body=bodies(nxt), mapped=command, reward=reward,
                                                success=info["GoalR"], done=done, time=nxt.timestep,
                                                touched=nxt.touched, valid=~ended)
        return jax.lax.scan(step, (s, jnp.array(False)), actions)[1]

    return jax.jit(jax.vmap(episode, in_axes=(0, 0, None)))


def run(name, target):
    state, fixed, params = load_from_json_file(name)
    a = short(name)
    s = AuditState(**vars(state))
    batch = jax.tree.map(lambda x: jnp.broadcast_to(x, (len(a), *np.shape(x))), s)
    batch = batch.replace(timestep=batch.timestep.at[SHORT].set(params.max_timesteps-1))
    i, position = overlap(load(name))
    if i < fixed.num_polygons:
        batch = batch.replace(polygon=batch.polygon.replace(position=batch.polygon.position.at[-1, i].set(position)))
    else:
        batch = batch.replace(circle=batch.circle.replace(position=batch.circle.position.at[-1, i-fixed.num_polygons].set(position)))
    t = time.monotonic()
    out = jax.device_get(runner(fixed)(batch, a, params))
    elapsed = time.monotonic()-t
    target.parent.mkdir(parents=True, exist_ok=True)
    masks = {f"mask_{k}": np.asarray(getattr(s, k).active) for k in ("joint", "thruster", "polygon", "circle")}
    np.savez_compressed(target, initial=np.asarray(bodies(s)), actions=a,
                        frame_skip=fixed.frame_skip, limit=params.max_timesteps, gravity=np.asarray(s.gravity),
                        roles=np.r_[s.polygon_shape_roles, s.circle_shape_roles],
                        motors=s.motor_bindings, thrusters=s.thruster_bindings,
                        joints_a=s.joint.a_index, joints_b=s.joint.b_index, owners=s.thruster.object_index,
                        movable=np.r_[s.polygon.inverse_mass, s.circle.inverse_mass] > 0,
                        **masks, **out)
    print(name, "batch seconds", round(elapsed, 3), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name in sys.argv[2:] or read("locks/inventory.json")["kinetix"]:
        run(name, root/(name+".npz"))
