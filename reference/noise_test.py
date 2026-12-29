"""Replay saved policies from the canonical start at several action-noise levels. Protocol: docs/stability-journal.md.

python -m reference.noise_test kinetix|nabla SCENE OUT.json NAME=RUN:UPDATE...     NAME is METHOD/SEED
sigma * nudge is added to every policy's deterministic action (NablaPO's output, PPO's mean), and the game limits the sum, as in training. Attempt i meets the
same nudges for every policy, method, simulator and, up to sigma, every level.
docs/noise-test.json was made with the action limited to [-1, 1] before the noise as well, which training does not do (journal, 2026-12-29).
`nabla` needs the learner environment and a GPU.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

LEVELS = (.05, .1, .2, .4)


def policies(scene):
    """{kind: (load, action)} for one observation."""
    from reference.ppo_score import network
    from reference.stability_score import act, load
    mean, load_ppo = network(scene)
    return dict(nablapo=(lambda f: load(f, "actor"), act), ppo=(load_ppo, lambda p, o: mean(p, o, None)))


def kinetix(scene, action):
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from reference.original import load_from_json_file
    level, fixed, params = load_from_json_file(scene)
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)
    key = jax.random.PRNGKey(1)
    first = env.reset(key, params, level)

    @jax.jit
    def play(p, sigma, nudges):  # nudges: (step, attempt, 6)
        def body(c, z):
            def one(obs, state, live, z, s):
                o, n, r, done, info = env.step(key, state, action(p, obs) + s * z, params)
                keep = lambda x, y: jnp.where(live, x, y)  # noqa: E731
                return (keep(o, obs), jax.tree.map(keep, n, state), live & ~done), (live & done & info["GoalR"], live & done & (r < -.5))
            return jax.vmap(one)(*c, z, sigma)
        n = len(sigma)
        start = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), first)
        _, (goal, hazard) = jax.lax.scan(body, (*start, jnp.ones(n, bool)), nudges)
        return goal.any(0), hazard.any(0)
    return play, params.max_timesteps


def nabla(scene, action):
    from playgrad.transfer import EngineTask, TransferConfig
    bridge = EngineTask(TransferConfig(env=scene)).make_task().bridge

    @jax.jit
    def play(p, sigma, nudges):
        def body(state, z):
            a = jax.vmap(lambda o: action(p, o))(jax.vmap(bridge.critic_obs)(state))
            return bridge.batch_step(state, a + sigma[:, None] * z), None  # finished rows stay as they ended
        end = jax.lax.scan(body, bridge.batch_reset(jax.random.PRNGKey(0), len(sigma)), nudges)[0]
        return end.scene.event > 0, (end.scene.event < 0) | end.invalid
    return play, bridge.limit


def main():
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("simulator", choices=("kinetix", "nabla"))
    q.add_argument("scene")
    q.add_argument("out", type=Path)
    q.add_argument("runs", nargs="+")
    q.add_argument("--attempts", type=int, default=1000)
    a = q.parse_args()
    if a.simulator == "nabla":
        jax.devices()  # JAX finds its GPU before Kinetix's packages join the path
        from reference.ppo_study import native_paths
        native_paths()
        from playgrad.native_ppo_bridge import flax_trace_api
        with flax_trace_api():
            return run(a)
    run(a)


def run(a):
    kinds = policies(a.scene)
    sigma = jnp.array([0.] + [s for s in LEVELS for _ in range(a.attempts)], jnp.float32)
    plays, rows = {}, []
    for item in a.runs:
        name, where = item.split("=")
        method, seed = name.split("/")
        run, update = where.rsplit(":", 1)
        kind = "nablapo" if method.startswith("NablaPO") else "ppo"
        load, action = kinds[kind]
        if kind not in plays:
            plays[kind], steps = dict(kinetix=kinetix, nabla=nabla)[a.simulator](a.scene, action)
            z = np.random.default_rng(20261229).standard_normal((steps, a.attempts, 6), np.float32)
            nudges = jnp.asarray(np.concatenate([z[:, :1]] + [z] * len(LEVELS), 1))
        params = load(Path(run) / f"dense/{int(update):06d}.npz")
        goal, hazard = (np.asarray(x) for x in plays[kind](params, sigma, nudges))
        cut = lambda x: {"0.0": float(x[0]), **{str(s): float(x[1 + i * a.attempts:1 + (i + 1) * a.attempts].mean())  # noqa: E731
                                                for i, s in enumerate(LEVELS)}}
        std = np.exp(np.asarray(params["params"]["log_std"])).tolist() if kind == "ppo" and "log_std" in params.get("params", {}) else None
        rows.append(dict(simulator=a.simulator, scene=a.scene, method=method, seed=int(seed), run=run, update=int(update),
                         attempts=a.attempts, wins=cut(goal), hazards=cut(hazard), learned_std=std))
        print(json.dumps({k: rows[-1][k] for k in ("simulator", "method", "seed", "wins")}), flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(rows=rows)))


if __name__ == "__main__":
    main()
