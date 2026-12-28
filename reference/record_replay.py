"""Record the noiseless canonical episode of saved policies in original Kinetix, for docs/replay.

python -m reference.record_replay SCENE OUT.json "LABEL=RUN:UPDATE"...     NablaPO labels start with NablaPO, others are PPO
Body poses are saved after every decision (1/30 s). PPO plays its average action. The result is Kinetix's own reward event.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from reference.noise_test import policies


def main():
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("scene")
    q.add_argument("out", type=Path)
    q.add_argument("runs", nargs="+")
    a = q.parse_args()
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.util.saving import load_from_json_file
    level, fixed, params = load_from_json_file(a.scene)
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)
    key = jax.random.PRNGKey(1)
    obs0, state0 = env.reset(key, params, level)
    pose = lambda s: jnp.concatenate([s.polygon.position, s.polygon.rotation[:, None]], -1)  # noqa: E731
    kinds, episodes = policies(a.scene), []
    active = np.asarray(state0.polygon.active)

    def play(action):
        @jax.jit
        def run(p):
            def body(c, _):
                obs, state = c
                act = jnp.clip(action(p, obs), -1., 1.)
                obs, state, r, done, info = env.step(key, state, act, params)
                return (obs, state), (pose(state), state.joint.global_position, act, r, done, info["GoalR"])
            return jax.lax.scan(body, (obs0, state0), None, params.max_timesteps)[1]
        return run

    runs = {k: play(v[1]) for k, v in kinds.items()}
    for item in a.runs:
        label, where = item.rsplit("=", 1)
        run, update = where.rsplit(":", 1)
        kind = "nablapo" if label.startswith("NablaPO") else "ppo"
        poses, joints, acts, r, done, goal = map(np.asarray, runs[kind](kinds[kind][0](Path(run) / f"dense/{int(update):06d}.npz")))
        n = int(done.argmax()) + 1 if done.any() else len(done)
        end = "goal" if goal[n - 1] and done[n - 1] else "hazard" if done[n - 1] and r[n - 1] < -.5 else "time"
        p = np.concatenate([np.asarray(pose(state0))[None], poses[:n]])[:, active]
        j = np.concatenate([np.asarray(state0.joint.global_position)[None], joints[:n]])[:, np.asarray(state0.joint.active)]
        episodes.append(dict(label=label, update=int(update), steps=n, end=end, poses=np.round(p, 4).tolist(), joints=np.round(j, 4).tolist()))
        print(label, end, n, "closest", float(np.linalg.norm(p[:, 4, :2] - p[:, 8, :2], axis=-1).min()) if a.scene.endswith("hopper") else "", flush=True)
    s = state0
    bodies = [dict(vertices=np.round(np.asarray(s.polygon.vertices[i][:int(s.polygon.n_vertices[i])]), 4).tolist(),
                   role=int(s.polygon_shape_roles[i]), fixed=bool(s.polygon.inverse_mass[i] == 0)) for i in np.flatnonzero(active)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(scene=a.scene, seconds_per_step=float(params.dt * fixed.frame_skip), limit=int(params.max_timesteps),
                                     bodies=bodies, episodes=episodes), separators=(",", ":")))


if __name__ == "__main__":
    main()
