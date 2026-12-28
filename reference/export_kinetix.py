"""Original Kinetix is isolated from the PlayGrad training process."""
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.util.saving import load_from_json_file
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from playgrad.files import read, write


def smoke(env, state, fixed, params):
    action = jnp.zeros(fixed.num_motor_bindings + fixed.num_thruster_bindings, jnp.float32)
    obs, nxt, reward, done, info = env.step(jax.random.PRNGKey(0), state, action, params)
    obs, reward = jax.device_get((obs, reward))
    finite_obs = bool(np.isfinite(obs).all())
    finite_reward = bool(np.isfinite(reward))
    row = dict(action=action.tolist(), obs_shape=list(obs.shape), finite_obs=finite_obs,
               finite_reward=finite_reward, reward=float(reward) if finite_reward else None,
               done=bool(done), success=bool(info["GoalR"]), timestep=int(nxt.timestep))
    if not (finite_obs and finite_reward and row["timestep"] == int(state.timestep)+1):
        row["error"] = "invalid no-op result"
    return row


def trajectories(env, initial, params):
    """Fixed-size rows for paired motion tests. NaN padding follows native end."""
    outputs = []
    for command in ([0.]*6, [.6, -.8, .3, -1., .45, 1.]):
        action = jnp.array(command, jnp.float32)
        state = initial
        rows = []
        for i in range(8):
            _, state, reward, done, info = env.step(jax.random.PRNGKey(i), state, action, params)
            bodies = jax.device_get((state.polygon, state.circle))
            fields = [np.column_stack((b.position, b.rotation, b.velocity, b.angular_velocity)) for b in bodies]
            event = int(info["GoalR"]) if not done or info["GoalR"] else -1
            row = np.r_[np.concatenate(fields).ravel(), reward, event]
            if not np.isfinite(row).all():
                raise ValueError("Nonfinite reference motion")
            rows.append(row)
            if done:
                break
        outputs.append(np.pad(np.asarray(rows, np.float32), ((0, 8-len(rows)), (0, 0)), constant_values=np.nan))
    return np.stack(outputs)


def trace(env, initial, params):
    cases = {}
    for name, strength in [("idle", 0.), ("weak", .25), ("strong", 1.)]:
        a = jnp.array([0., 0., 0., 0., strength, 0.])
        state = initial
        rows = []
        for i in range(40):
            _, state, reward, done, info = env.step(jax.random.PRNGKey(i), state, a, params)
            bodies = (state.polygon, state.circle)
            def stack(key):
                return np.concatenate([np.asarray(getattr(b, key)) for b in bodies])[4:].tolist()
            rows.append(dict(position=stack("position"), velocity=stack("velocity"),
                             rotation=stack("rotation"), angular_velocity=stack("angular_velocity"),
                             done=bool(done), reward=float(reward), success=bool(info["GoalR"]),
                             distance=float(info["distance"])))
            if done:
                break
        cases[name] = dict(action=a.tolist(), steps=rows)
    return cases


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    # Keep variable timings outside the hashed fixture files.
    timings = out / "kinetix-timings.jsonl"
    timings.write_text("")
    result = {}
    motion = {}
    for level in read("locks/inventory.json")["kinetix"]:
        began = time.perf_counter()
        timing = {"level": level}
        try:
            state, fixed, params = load_from_json_file(level)
            timing["load_seconds"] = time.perf_counter() - began
            result[level] = dict(frame_skip=fixed.frame_skip, dt=float(params.dt),
                                 limit=params.max_timesteps, screen=list(fixed.screen_dim),
                                 downscale=fixed.downscale)
            env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT,
                                    None, params, fixed, auto_reset=False)
            start = time.perf_counter()
            result[level].update(smoke(env, state, fixed, params))
            timing["step_seconds_including_jit"] = time.perf_counter() - start
            motion[level] = trajectories(env, state, params)
            if level == "s/h4_thrust_aim":
                write(out / "thrust.json", trace(env, state, params))
        except Exception as exc:
            result.setdefault(level, {})["error"] = repr(exc)
        timing["total_seconds"] = time.perf_counter() - began
        with timings.open("a") as log:
            print(json.dumps(timing), file=log)
        print(level, result[level])
        write(out / "kinetix.json", result)
    if any("error" in row for row in result.values()):
        raise SystemExit(1)
    np.savez_compressed(out/"motion.npz", **motion)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
