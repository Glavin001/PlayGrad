"""What original Kinetix really does with each authored level, as numbers. No search, no training, no policy.

python -m reference.level_facts OUT.npz [LEVEL ...]     (CPU, environment .venv-kinetix)
tests/test_level_fidelity.py compares these with the level files and with PlayGrad's version of each level. Per level:
  loaded   the state after our loader (Kinetix's, with the authors' gravity put back in ten levels): gravity, masses, positions, thrusters, joints, limits
  dv       velocity change in one physics step from gravity, motors and thrusters alone, measured in the real Jax2D engine with its contact
           and joint solver switched off, for several poses, speeds and controls
  events   what the game reports when a green body is put on a goal, or on a hazard
Also: which saved fields Kinetix's own loader does not take over, for the shipped files and for the files of the paper's version.
"""
import argparse
import copy
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax2d.engine import PhysicsEngine
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ContinuousActions, ObservationType
from kinetix.util.saving import import_env_state_from_json

from reference.original import load_from_json_file

ROOT = Path(__file__).parents[1] / "upstream"
SHIPPED, PAPER = ROOT / "Kinetix/kinetix/levels", ROOT / "Kinetix-paper/worlds"
CASES = 24
# Not authored: caches, a drawing aid, and the matrix that both loaders compute again from the joints
SKIP = "highlighted", "collision_matrix", "acc_rr_manifolds", "acc_cr_manifolds", "acc_cc_manifolds"


def listed(x):
    if isinstance(x, dict) and "0" in x:
        return [listed(x[str(i)]) for i in range(len(x))]
    return x


def fields(scene):
    """saved values by field: polygon.position -> (12, 2)"""
    s, out = scene["env_state"], {"gravity": listed(scene["env_state"]["gravity"])}
    for kind in ("polygon", "circle", "joint", "thruster"):
        for k in s[kind][0]:
            out[f"{kind}.{k}"] = [listed(b[k]) for b in s[kind]]
    return {k: np.array(v, np.float64) for k, v in out.items() if k.split(".")[-1] not in SKIP}


def taken(state, key):
    """the loaded value of a saved field"""
    if key == "gravity":
        return state.gravity
    kind, k = key.split(".")
    renamed = {"role": f"{kind}_shape_roles", "density": f"{kind}_densities", "motor_binding": "motor_bindings", "thruster_binding": "thruster_bindings"}
    return getattr(state, renamed[k]) if k in renamed else getattr(getattr(state, kind), k)


def differs(scene, state):
    saved = fields(scene)
    return [k for k, v in saved.items() if np.abs(v - np.asarray(taken(state, k), np.float64)).max() > 1e-6 * max(1, np.abs(v).max())]


def load(path):
    scene = json.loads(Path(path).read_text())
    return scene, *import_env_state_from_json(copy.deepcopy(scene))  # the loader changes its input


def ignored(path):
    """Change one saved field at a time. The loader must change with it, whatever the normal value is."""
    base, out = json.loads(Path(path).read_text()), []
    for key in fields(base):
        scene = copy.deepcopy(base)
        kind, _, k = key.partition(".")
        rows = [scene["env_state"]["gravity"]] if key == "gravity" else scene["env_state"][kind]

        def bump(x):
            if isinstance(x, dict):
                return {i: bump(v) for i, v in x.items()}
            return (not x) if isinstance(x, bool) else x + 1
        if key == "gravity":
            scene["env_state"]["gravity"] = bump(rows[0])
        else:
            rows[-1][k] = bump(rows[-1][k])
        want = fields(scene)[key]
        got = np.asarray(taken(import_env_state_from_json(scene)[0], key), np.float64)
        if np.abs(want - got).max() > 1e-4:
            out.append(key)
    return out


def bodies(state, name):
    return jnp.concatenate([getattr(state.polygon, name), getattr(state.circle, name)])


def place(state, q, v):
    """q, v: (body, 3), as x, y, angle"""
    n = len(state.polygon.rotation)
    put = lambda b, q, v: b.replace(position=q[:, :2], rotation=q[:, 2], velocity=v[:, :2], angular_velocity=v[:, 2])  # noqa: E731
    return state.replace(polygon=put(state.polygon, q[:n], v[:n]), circle=put(state.circle, q[n:], v[n:]))


def pose(state, names=("position", "rotation")):
    return jnp.concatenate([bodies(state, names[0]), bodies(state, names[1])[:, None]], 1)


def programs(fixed, params):
    free = PhysicsEngine(fixed.replace(num_solver_iterations=0, do_warm_starting=False))
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)
    control = ContinuousActions(params, fixed)

    def forces(state, params, q, v, a):
        s = place(state, q, v)
        s, _ = free.step(s, params, control.process_action(a, s, fixed))
        return pose(s, ("velocity", "angular_velocity")) - v

    def event(state, params, q):
        _, _, _, _, info = env.step(jax.random.PRNGKey(0), place(state, q, jnp.zeros_like(q)), jnp.zeros(6), params)
        s = place(state, q, jnp.zeros_like(q))
        _, (reward, _, _) = jax.lax.scan(lambda s, _: (lambda t, m: (t, (env.compute_reward_info(t, m)[0], 0, 0)))(
            *env.physics_engine.step(s, params, env.action_type.process_action(jnp.zeros(6), s, fixed))), s, None, fixed.frame_skip)
        return info["GoalR"], reward
    return jax.jit(jax.vmap(forces, (None, None, 0, 0, 0))), jax.jit(jax.vmap(event, (None, None, 0)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("levels", nargs="*")
    a = p.parse_args()
    names = a.levels or sorted(f"{f.parent.name}/{f.stem}" for f in SHIPPED.glob("[sml]/*.json"))
    made, out, summary = {}, {}, dict(shipped={}, paper={}, ignored=ignored(SHIPPED / "l/h4_cartpole.json"))
    for i, name in enumerate(names):
        scene, state, fixed, params = load(SHIPPED / f"{name}.json")
        summary["shipped"][name] = differs(scene, state)
        state, fixed, params = load_from_json_file(name)  # from here on the level as we play it
        if PAPER.exists():
            summary["paper"][name] = differs(*load(PAPER / f"{name}.json")[:2])
        if name[0] not in made:
            made[name[0]] = programs(fixed, params)
        forces, event = made[name[0]]
        moving = np.asarray(bodies(state, "active") & (bodies(state, "inverse_mass") > 0))
        q0, r = np.asarray(pose(state)), np.random.default_rng(i)
        shift = moving[:, None] * np.ones(3)
        q = q0 + shift * r.normal(0, [.2, .2, .7], (CASES, *q0.shape))
        v = shift * r.normal(0, [1, 1, 3], (CASES, *q0.shape))
        q[:8], v[:8] = q0, 0
        c = r.uniform(-1, 1, (CASES, 6))
        c[:8] = np.concatenate([np.zeros((1, 6)), np.eye(6), -np.ones((1, 6))])
        c[:, 4:] = np.abs(c[:, 4:])
        out[f"{name}|q"], out[f"{name}|v"], out[f"{name}|a"] = q, v, c
        out[f"{name}|dv"] = np.asarray(forces(state, params, jnp.float32(q), jnp.float32(v), jnp.float32(c)))
        for k in fields(scene):
            out[f"{name}|{k}"] = np.asarray(taken(state, k))
        out[f"{name}|collide"] = np.asarray(state.collision_matrix)
        out[f"{name}|limits"] = np.array([params.max_timesteps, params.dt, fixed.frame_skip])
        # one green body and one goal or hazard, whichever can move is put on the other
        role = np.concatenate([np.asarray(state.polygon_shape_roles), np.asarray(state.circle_shape_roles)]) * np.asarray(bodies(state, "active"))
        pairs = [(i, j) for i in np.flatnonzero(role == 1) for j in np.flatnonzero(role > 1) if moving[i] or moving[j]]
        poses = np.repeat(q0[None], max(len(pairs), 1), 0)
        for k, (i, j) in enumerate(pairs):
            m, still = (i, j) if moving[i] else (j, i)
            poses[k, m, :2] = q0[still, :2]
        batch = np.concatenate([poses, np.repeat(q0[None], 40 - len(poses), 0)])  # one compilation for all levels of a size
        goal, reward = event(state, params, jnp.float32(batch))
        out[f"{name}|pairs"] = np.array([(i, j, role[j]) for i, j in pairs]).reshape(-1, 3)
        out[f"{name}|pair_q"], out[f"{name}|goal"], out[f"{name}|reward"] = poses, np.asarray(goal)[:len(poses)], np.asarray(reward)[:len(poses)]
    np.savez_compressed(a.out, summary=json.dumps(summary), **out)
    print({k: ({n: d for n, d in v.items() if d} if isinstance(v, dict) else v) for k, v in summary.items()})


if __name__ == "__main__":
    main()
