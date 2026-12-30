"""PPO with starts along a controller's winning run. Runs in its own process, because it needs both Python installations. CPU, MuJoCo in place of the CUDA engine."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT, SCENE = Path(__file__).resolve().parents[1], sys.argv[1] if __name__ == "__main__" else None


@pytest.mark.parametrize("scene", ("l/h2_car_ramp", "l/h15_swing_up"))
def test_starts_and_two_updates(scene):
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, __file__, scene], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]


def test_plain_ppo_through_the_study_script():
    """The path of a GPU job `ppo-nabla`: no practice starts, two updates."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, __file__, "l/h15_swing_up", "plain"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]


def fixture():
    import jax
    import numpy as np

    from playgrad.engine import State, batch_reset

    class Mujoco:
        def __init__(self, level):
            self.level = level

        def reset(self, n):
            return batch_reset(self.level.reset(), n)

        def step(self, state, action):
            return jax.pure_callback(self.rows, jax.tree.map(jax.ShapeDtypeStruct.like, state), state, action)

        def rows(self, state, action):
            out = []
            for i, a in enumerate(np.asarray(action)):
                out.append(self.level.step(self.level.reset() | {k: np.asarray(x[i]).tolist() for k, x in state._asdict().items()}, a))
            return State(*(np.asarray([r[k] for r in out], x.dtype) for k, x in state._asdict().items()))

    return Mujoco


def probe():
    from unittest.mock import patch

    from reference.ppo_study import native_paths
    native_paths()
    import jax
    import jax.numpy as jnp
    import numpy as np

    from playgrad import native_ppo_bridge, ppo_demo_starts, transfer
    from scripts import kinetix_family_ppo

    Mujoco = fixture()
    level = transfer.EngineTask.level(SCENE)
    allowed = kinetix_family_ppo.LEVELS
    with patch.object(transfer, "Engine", return_value=Mujoco(level)):
        t = ppo_demo_starts.native_ppo(SCENE)
        with patch.multiple(kinetix_family_ppo, LEVELS=(SCENE,)), patch.object(native_ppo_bridge, "LEVELS", (SCENE,)):
            plain = native_ppo_bridge.native_ppo(SCENE)
    assert kinetix_family_ppo.LEVELS == native_ppo_bridge.LEVELS == allowed
    different = {k: (plain.config[k], t.config[k]) for k in plain.config if str(plain.config[k]) != str(t.config[k])}
    print("settings that differ", different)
    assert different.keys() <= {"random_hash", "log_save_path"}
    np.testing.assert_array_equal(t.mask, plain.mask)

    run, keys = transfer.demo(SCENE), jax.random.split(jax.random.PRNGKey(0), 4096)
    (oa, a), (ob, b) = (jax.vmap(x.gym.reset, (0, None))(keys, x.params) for x in (t, plain))
    a, b = a.env_state, b.env_state
    step = np.asarray(a.ep)
    normal = step == 0
    assert .48 < normal.mean() < .54 and set(step) == set(run["step"].tolist())
    for k, v in run.items():
        np.testing.assert_array_equal(getattr(a.scene, k), v[step])
    changed = {jax.tree_util.keystr(k) for (k, x), y in zip(jax.tree_util.tree_flatten_with_path(a)[0], jax.tree.leaves(b)) if not np.array_equal(x, y)}
    assert changed == {".ep", *(f".scene.{k}" for k in run)}
    np.testing.assert_array_equal(np.asarray(oa)[normal], np.asarray(ob)[normal])
    # what NablaPO's critic and policy see from the same moment
    bridge = t.gym._env.bridge
    np.testing.assert_allclose(oa, jax.vmap(bridge.critic_obs)(a), rtol=0, atol=1e-6)  # two compilations round differently
    assert not np.asarray(bridge.terminated(a) | bridge.truncated(a)).any()

    t.config.update(seed=1, num_train_envs=64)
    update, state = t.initialize()
    starts = np.asarray(state.env_state.env_state.ep)
    assert 0 < (starts > 0).sum() < 64
    before = state.train_state.params
    with native_ppo_bridge.flax_trace_api():
        go = update.lower(state, None).compile()
    for _ in range(2):
        state, metrics = go(state, None)
        print({k: float(v) for k, v in metrics.items() if np.size(v) == 1})
    after = state.train_state.params
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(after)) and not all(map(np.array_equal, jax.tree.leaves(before), jax.tree.leaves(after)))
    # episodes that ended inside the rollout also restarted along the run
    assert len(set(np.asarray(state.env_state.env_state.ep).tolist())) > 2
    assert jnp.isfinite(state.last_obs).all()
    print("ok")


def plain_probe():
    from unittest.mock import patch

    from reference import ppo_study
    ppo_study.native_paths()
    import jax
    import numpy as np

    from playgrad import native_ppo_bridge, transfer
    from scripts import kinetix_family_ppo

    allowed, real = kinetix_family_ppo.LEVELS, native_ppo_bridge.native_ppo

    def small(level):  # 64 games, MuJoCo in place of the CUDA engine
        t = real(level)
        assert type(t.gym._env) is native_ppo_bridge.NativeGym  # normal starts
        t.config.update(num_train_envs=64)
        return t
    with patch.object(transfer, "Engine", return_value=fixture()(transfer.EngineTask.level(SCENE))), patch.object(native_ppo_bridge, "native_ppo", small):
        update, state, cfg, scope = ppo_study.trainer("nabla", SCENE, 3)
    assert kinetix_family_ppo.LEVELS == native_ppo_bridge.LEVELS == allowed and cfg["seed"] == 3
    s = state.env_state.env_state
    assert not np.asarray(s.ep).any() and (np.asarray(s.scene.q) == np.asarray(s.scene.q)[0]).all()  # every game at the normal start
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
    plain_probe() if sys.argv[2:] else probe()
