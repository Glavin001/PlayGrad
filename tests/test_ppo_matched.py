"""PPO with NablaPO's settings. Its own process, CPU, MuJoCo in place of the CUDA engine, like tests/test_ppo_demo_starts.py."""
import os
from pathlib import Path
import subprocess
import sys

ROOT, SCENE = Path(__file__).resolve().parents[1], "l/h2_car_ramp"


def test_matched_ppo():
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, __file__], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]


def advantages(source):
    """Kinetix's own _calculate_gae, cut out of make_train."""
    import textwrap
    a, b = source.index("            def _calculate_gae("), source.index("            advantages, targets = _calculate_gae(")
    return textwrap.dedent(source[a:b])


def probe():
    import inspect
    import tempfile
    from types import SimpleNamespace
    from unittest.mock import patch

    from reference.ppo_study import native_paths
    native_paths()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from experiments import ppo
    from nablapo.core.critic import td_lambda

    from playgrad import native_ppo_bridge, ppo_demo_starts, ppo_matched, transfer
    from tests.test_ppo_demo_starts import fixture

    before = inspect.getsource(ppo.make_train)
    with patch.object(transfer, "Engine", return_value=fixture()(transfer.EngineTask.level(SCENE))):
        t, base = ppo_matched.native_ppo(SCENE), ppo_demo_starts.native_ppo(SCENE)
    learner = ppo_matched.recipe(SCENE)
    different = {k: t.config[k] for k in base.config if str(base.config[k]) != str(t.config[k]) and k not in ("random_hash", "log_save_path")}
    assert different == dict(gamma=.99, gae_lambda=.95, rms_norm=True) and learner.window.act_noise == .2, different

    # the starts and the step are those of the first PPO run. New: the last observation of a game that ran out of time
    keys = jax.random.split(jax.random.PRNGKey(0), 64)
    (oa, a), (ob, b) = (jax.vmap(x.gym.reset, (0, None))(keys, x.params) for x in (t, base))
    same = lambda x, y: all(map(np.array_equal, jax.tree.leaves(x), jax.tree.leaves(y)))  # noqa: E731
    assert same((oa, a), (ob, b))
    late = jnp.arange(64) % 4 == 0
    inner = a.env_state
    clock = jnp.where(late, 255, inner.ep)
    a = a.replace(env_state=inner._replace(ep=clock, scene=inner.scene._replace(step=clock)))
    action = jax.random.normal(jax.random.PRNGKey(1), (64, 6))
    *x, info = jax.vmap(t.gym.step, (0, 0, 0, None))(keys, a, action, t.params)
    *y, plain = jax.vmap(base.gym.step, (0, 0, 0, None))(keys, a, action, base.params)
    assert same(x, y) and same({k: info[k] for k in plain}, plain) and info.keys() - plain.keys() == {"timeout", "final_obs"}
    ended = np.asarray(x[3])
    timeout = np.asarray(info["timeout"])
    assert timeout.sum() >= 10 and (np.asarray(late) >= timeout).all() and (ended >= timeout).all() and (ended & ~timeout).any()
    np.testing.assert_allclose(np.asarray(info["final_obs"])[~ended], np.asarray(x[0])[~ended], atol=1e-6)
    assert not np.allclose(np.asarray(info["final_obs"])[timeout], np.asarray(x[0])[timeout])

    # PPO's targets with the added value equal NablaPO's lambda-returns
    rng, n, h = np.random.default_rng(0), 50, 16
    r, v, last = rng.normal(size=(h, n)), rng.normal(size=(h, n)), rng.normal(size=n)
    term, out_of_time = rng.random((h, n)) < .1, rng.random((h, n)) < .1
    out_of_time &= ~term
    done, end = term | out_of_time, rng.normal(size=(h, n))
    v2 = np.where(done, end, np.concatenate([v[1:], last[None]]))
    space = dict(jax=jax, jnp=jnp, config=t.config)
    exec(advantages(before), space)
    row = SimpleNamespace(done=np.concatenate([np.zeros((1, n), bool), done[:-1]]), value=v, reward=r + np.where(out_of_time, t.config["gamma"] * end, 0))
    from collections import namedtuple
    traj = namedtuple("Traj", "done value reward")(*(jnp.asarray(x) for x in (row.done, row.value, row.reward)))
    _, target = space["_calculate_gae"](traj, jnp.asarray(last), jnp.asarray(done[-1]))
    np.testing.assert_allclose(target, td_lambda(jnp.asarray(r), jnp.asarray(term), jnp.asarray(done), jnp.asarray(v2), .99, .95), atol=1e-5)

    t.config.update(seed=1, num_train_envs=64)
    update, state = t.initialize()
    assert inspect.getsource(ppo.make_train) == before
    saver = ppo_matched.Saver(SCENE, 131072)
    assert saver.every == 32
    saver.update(state)
    assert [w.shape for w, _ in saver.live] == [(679, 256), (256, 256), (256, 256), (256, 6)]
    assert [w.shape for w, _ in saver.critic] == [(679, 256), (256, 128), (128, 1)]
    with native_ppo_bridge.flax_trace_api():
        go = update.lower(state, None).compile()
    for _ in range(2):
        state, metrics = go(state, None)
        saver.update(state)
    print({k: float(v) for k, v in metrics.items() if np.size(v) == 1})
    np.testing.assert_allclose(state.extra["rms"][2], 2 * 64 * 64, rtol=1e-5)
    with tempfile.TemporaryDirectory() as d:
        assert saver.save(d + "/x.npz")
        z = np.load(d + "/x.npz")
    # the saved policy, played as the scoring code plays NablaPO's, is the network's average action
    from reference.stability_score import act
    p = {k: dict(net=[(z[f"{k}/['net'][{i}][0]"], z[f"{k}/['net'][{i}][1]"]) for i in range(4)], norm=[z[f"{k}/['obs_norm'][{i}]"] for i in range(2)]) for k in ("live", "actor")}
    obs = state.last_obs
    with native_ppo_bridge.flax_trace_api():
        _, pi, value = state.train_state.apply_fn(state.train_state.params, state.hstate, (ppo_matched.normalize(state.extra["rms"], obs, 1e-8)[None], state.last_done[None]))
    np.testing.assert_allclose(act(p["live"], obs), pi.mean()[0], atol=1e-5)
    w, b = p["live"]["net"][-1]
    np.testing.assert_allclose(act(p["live"] | dict(net=[*p["live"]["net"][:-1], (w, b + 5)]), obs), pi.mean()[0] + 5, atol=1e-5)  # the game limits a command, after any noise
    np.testing.assert_allclose(pi.stddev(), .2, rtol=1e-6)
    assert jnp.isfinite(value).all() and not np.array_equal(p["live"]["net"][0][0], p["actor"]["net"][0][0])
    print("ok")


if __name__ == "__main__":
    probe()
