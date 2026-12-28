"""Isolated upstream Kinetix, including its real Jax2D dynamics and LogWrapper."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.environment.wrappers import LogWrapper
from kinetix.util.saving import load_from_json_file

from playgrad.files import sha, write

CASES = ("s/h4_thrust_aim", "s/h2_one_wheel_car", "m/arm_left", "l/h6_lorry")
COMMANDS = np.float32(
    [[0] * 6, [-2, 2, 0.1, -0.1, -0.5, 2], [0.3, -0.2, 0.5, -0.5, 0.7, 0.6]]
)
KEY = jax.random.PRNGKey(94)


def oracle(name):
    base, fixed, params = load_from_json_file(name)

    def factory(kind, auto=False):
        return make_kinetix_env(
            ActionType.CONTINUOUS, kind, None, params, fixed, auto_reset=auto
        )

    flat = factory(ObservationType.SYMBOLIC_FLAT)
    padded = factory(ObservationType.SYMBOLIC_FLAT_PADDED)
    entity = factory(ObservationType.SYMBOLIC_ENTITY)
    controls = flat.action_type
    space = flat.action_space(params)

    def all_obs(state):
        return {
            "symbolic_flat": flat.get_obs(state),
            "symbolic_flat_padded": padded.get_obs(state),
            **vars(entity.get_obs(state)),
        }

    out = {
        "low": space.low,
        "high": space.high,
        "noop": controls.noop_action(),
        "command": COMMANDS,
    }
    for auto in (False, True):
        state = base.replace(motor_auto=jnp.full_like(base.motor_auto, auto))
        out["bound_auto" if auto else "bound"] = jax.vmap(
            lambda a, state=state: controls.process_action(a, state, fixed)
        )(COMMANDS)
    out.update({"reset_" + k: v for k, v in jax.jit(all_obs)(base).items()})
    if name != CASES[0]:
        return out

    # Overlaps from a small nonzero center displacement avoid coincident normals.
    def place(*which):
        xy = base.circle.position
        for k in which:
            xy = xy.at[k].set(
                base.polygon.position[4] + jnp.float32([0.13 * (-1) ** k, 0.0])
            )
        return base.replace(circle=base.circle.replace(position=xy))

    states = (
        base,
        base.replace(timestep=8, last_distance=4.1),
        base.replace(timestep=params.max_timesteps - 1, last_distance=4.1),
        place(1),
        place(0),
        place(0, 1),
        place(1).replace(timestep=params.max_timesteps - 1),
    )
    labels = [
        "cold",
        "warm",
        "timeout",
        "goal",
        "hazard",
        "simultaneous",
        "goal_at_limit",
    ]
    actions = np.tile(COMMANDS[-1], (len(states), 1))
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
    manual = LogWrapper(flat)
    automatic = LogWrapper(factory(ObservationType.SYMBOLIC_FLAT, True))

    def vectors(s):
        def block(b):
            return jnp.column_stack(
                (b.position, b.rotation, b.velocity, b.angular_velocity)
            )

        return jnp.concatenate((block(s.polygon), block(s.circle)))

    def transition(s, a):
        _, logged = manual.reset(KEY, params, s)
        logged = logged.replace(
            episode_lengths=s.timestep, episode_returns=jnp.float32(0.25)
        )
        _, end, reward, done, info = manual.step(KEY, logged, a, params)
        auto_obs, auto_state, r2, d2, i2 = automatic.step(KEY, logged, a, params, base)
        return {
            "before": vectors(s),
            "after": vectors(end.env_state),
            "step": s.timestep,
            "distance": s.last_distance,
            "reward": reward,
            "done": done,
            "next_distance": end.env_state.last_distance,
            "next_step": end.env_state.timestep,
            "auto_obs": auto_obs,
            "auto_step": auto_state.env_state.timestep,
            "same_auto_metrics": (r2 == reward)
            & (d2 == done)
            & (i2["GoalR"] == info["GoalR"]),
            **{"info_" + k: v for k, v in info.items()},
            **{"after_" + k: v for k, v in all_obs(end.env_state).items()},
        }

    out.update(jax.jit(jax.vmap(transition))(states, actions))
    out["labels"], out["actions"] = labels, actions

    def deriv(u):
        s = base.replace(last_distance=jnp.float32(4.1))
        a = jnp.zeros(6).at[4].set(u)
        obs, nxt, reward, _, _ = flat.step(KEY, s, a, params)
        return jnp.stack([jnp.sum(obs), nxt.polygon.position[4, 0], reward])

    out["jvp"] = jax.jit(lambda u: jax.jvp(deriv, (u,), (jnp.float32(1),))[1])(
        jnp.float32(0.7)
    )
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for i, name in enumerate(CASES):
        path = folder / f"{i}.npz"
        np.savez_compressed(path, **jax.device_get(oracle(name)))
        files[name] = {"file": path.name, "sha256": sha(path)}
        print(name, flush=True)
    write(
        folder / "index.json",
        {"jax": jax.__version__, "files": files, "capture": sha(__file__)},
    )
