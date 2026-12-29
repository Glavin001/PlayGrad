"""Do policies trained on NablaEngine lose in original Kinetix because of how Jax2D closes gaps in joints?

JAX_PLATFORMS=cpu PYTHONPATH=.:upstream/Kinetix .venv-kinetix/bin/python -m reference.joint_correction SCENE RUN...

Jax2D closes a gap in a joint by moving both bodies without turning them (baumgarte_coefficient_joints_p). NablaEngine and MuJoCo do not.
Plays every saved policy of NablaPO and PPO runs from the normal start without noise, in the original as it is and with only that number at 0.
The second game is a DIAGNOSTIC. It is not the original, and a win there is not a win in Kinetix. About 1 minute per run.
"""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType

from reference.original import load_from_json_file

BATCH = 41


def player(scene, policy, change):
    level, fixed, params = load_from_json_file(scene)
    params = params.replace(**change)
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)
    key = jax.random.PRNGKey(0)

    def play(p):
        def body(c, _):
            state, obs, live, won = c
            obs, state, _, done, info = env.step(key, state, policy(p, obs), params)
            return (state, obs, live & ~done, won | (live & done & info["GoalR"])), None
        return jax.lax.scan(body, (level, env.get_obs(level), True, False), None, params.max_timesteps)[0][3]
    return jax.jit(jax.vmap(play))


def tools(scene, run):
    """(policy, loader, decisions per update)"""
    if (run / "ppo.json").exists():
        from reference.ppo_score import network
        policy, load = network(scene)
        return (lambda p, o: policy(p, o, jax.random.PRNGKey(0))), load, 131072
    from reference.stability_score import act, load
    return (lambda p, o: act(p, o).reshape(-1)), (lambda f: load(f, "actor")), 4096


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("scene")
    a.add_argument("runs", nargs="+", type=Path)
    a = a.parse_args()
    for run in a.runs:
        policy, load, decisions = tools(a.scene, run)
        files = sorted((run / "dense").glob("*.npz"))
        for name, change in (("original", {}), ("diagnostic", dict(baumgarte_coefficient_joints_p=0.))):
            play, won = player(a.scene, policy, change), []
            for i in range(0, len(files), BATCH):
                ps = [load(f) for f in files[i:i + BATCH]]
                won += np.asarray(play(jax.tree.map(lambda *x: jnp.stack(x), *ps + [ps[-1]] * (BATCH - len(ps)))))[:len(ps)].tolist()
            at = [int(f.stem) * decisions / 1e6 for f in files]
            first = next((round(m, 2) for m, w in zip(at, won) if w), None)
            ten = next((round(at[i], 2) for i in range(len(won) - 9) if all(won[i:i + 10])), None)
            print(run.name, name, f"wins {sum(won)} of {len(won)}, last ten {sum(won[-10:])}, first at {first}M, ten in a row from {ten}M", flush=True)


if __name__ == "__main__":
    main()
