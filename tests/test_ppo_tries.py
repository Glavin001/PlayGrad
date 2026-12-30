"""PPO with NablaPO's random pushes. Runs in its own process, because it needs both Python installations. CPU, MuJoCo in place of the CUDA engine."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("part", ("pushes", "updates"))
def test_ppo_tries(part):
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": f"{ROOT}:{ROOT / 'tests'}"}
    r = subprocess.run([sys.executable, __file__, part], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]


SCENE, N = "l/h2_car_ramp", 1024


def pushes():
    """What the physics receives, over one whole game and into the next"""
    from unittest.mock import patch

    from reference.ppo_study import native_paths
    native_paths()
    import jax
    import jax.numpy as jnp
    import numpy as np

    from playgrad import native_ppo_bridge, ppo_tries, transfer
    from scripts import kinetix_family_ppo
    from test_ppo_demo_starts import fixture

    allowed = kinetix_family_ppo.LEVELS
    with patch.object(transfer, "Engine", return_value=fixture()(transfer.EngineTask.level(SCENE))):
        t = ppo_tries.native_ppo(SCENE)
        with patch.multiple(kinetix_family_ppo, LEVELS=(SCENE,)), patch.object(native_ppo_bridge, "LEVELS", (SCENE,)):
            plain = native_ppo_bridge.native_ppo(SCENE)
    assert kinetix_family_ppo.LEVELS == native_ppo_bridge.LEVELS == allowed and native_ppo_bridge.NativeGym is type(plain.gym._env)
    assert {k for k in plain.config if str(plain.config[k]) != str(t.config[k])} <= {"random_hash", "log_save_path"}
    a, b = t.gym._env, plain.gym._env

    def physics(state, action):  # writes the command it receives into the state, and moves the clock
        return state._replace(ep=state.ep + 1, scene=state.scene._replace(step=state.scene.step + 1, q=state.scene.q.at[:6].set(action)))
    a._step = b._step = physics
    keys = lambda i: jax.random.split(jax.random.PRNGKey(i), N)  # noqa: E731
    (oa, x), (ob, y) = (jax.vmap(g.reset)(keys(0)) for g in (a, b))
    same = lambda p, q: all(jax.tree.leaves(jax.tree.map(np.array_equal, p, q)))  # noqa: E731
    assert same(oa, ob) and same(x.game, y) and .45 < float((x.trial > 0).mean()) < .55
    mine = jnp.float32(np.random.default_rng(0).uniform(-1, 1, (N, 6)))
    go_a, go_b = (jax.jit(jax.vmap(g.step, (0, 0, 0))) for g in (a, b))
    used, commands, trials, limit = [], [], [np.asarray(x.trial)], a.bridge.limit
    for i in range(limit + 41):
        use = np.asarray(jax.vmap(a.tried)(x)[0])
        oa, x, ra, da, ia = go_a(keys(i + 1), x, mine)
        ob, y, rb, db, ib = go_b(keys(i + 1), y, mine)
        assert (da == db).all() and bool(da.all()) == bool(da.any()) == (i == limit - 1) and same(ia["GoalR"], ib["GoalR"])
        assert (np.asarray(x.game.ep) == np.asarray(y.ep)).all()
        if not da.any():  # after the last decision the state is the next game's start
            assert same(jax.tree.map(lambda v: v[~use], x.game), jax.tree.map(lambda v: v[~use], y))
        used.append(use), commands.append(np.asarray(x.game.scene.q[:, :6])), trials.append(np.asarray(x.trial))
    assert all((v == trials[0]).all() for v in trials[:limit]) and all((v == trials[-1]).all() for v in trials[limit:])
    assert .45 < (trials[-1] > 0).mean() < .55 and (trials[-1] != trials[0]).mean() > .7
    used, commands = np.array(used), np.array(commands)
    assert not used[:limit, trials[0] == 0].any() and .45 < used[:limit, trials[0] > 0].mean() < .55
    for start in (0, 40, 80, limit):
        u, c = used[start:start + 40], commands[start:start + 40]
        assert (u == u[0]).all() and (c[:, u[0]] == c[0][u[0]]).all() and np.abs(c[0][u[0]]).max() <= 1
        assert (c[0][u[0]] != np.asarray(mine)[u[0]]).any(-1).all()
    both = used[0] & used[40]
    assert both.sum() > 60 and (commands[0][both] != commands[40][both]).any(-1).all()

    # the same draw as NablaPO's pushes for the same games
    from types import SimpleNamespace as S
    env = transfer.LongTriesEnv
    ref = env.tried(S(nu=6, hold=lambda _: env.HOLD), S(ts=S(aux={"trial": x.trial}, t=x.game.ep)))
    assert same(ref, jax.vmap(a.tried)(x))
    print("ok")


def updates():
    """The path of a GPU job `ppo-nabla-tries`: two updates of 64 games"""
    from unittest.mock import patch

    from reference import ppo_study
    ppo_study.native_paths()
    import jax
    import numpy as np

    from playgrad import ppo_tries, transfer
    from test_ppo_demo_starts import fixture

    real = ppo_tries.native_ppo

    def small(level):
        t = real(level)
        t.config.update(num_train_envs=64)
        return t
    with patch.object(transfer, "Engine", return_value=fixture()(transfer.EngineTask.level(SCENE))), patch.object(ppo_tries, "native_ppo", small):
        update, state, cfg, scope = ppo_study.trainer("nabla-tries", SCENE, 3)
    s = state.env_state.env_state
    assert cfg["seed"] == 3 and type(s) is ppo_tries.TrialState and 16 < int((s.trial > 0).sum()) < 48 and not np.asarray(s.game.ep).any()
    before = state.train_state.params
    with scope():
        go = update.lower(state, None).compile()
    for _ in range(2):
        state, metrics = go(state, None)
        print({k: float(v) for k, v in metrics.items() if np.size(v) == 1})
    after = state.train_state.params
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(after)) and not all(map(np.array_equal, jax.tree.leaves(before), jax.tree.leaves(after)))
    print("ok")


if __name__ == "__main__":
    dict(pushes=pushes, updates=updates)[sys.argv[1]]()
