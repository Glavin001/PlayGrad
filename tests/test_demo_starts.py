"""Training episodes that start along a hand-written controller's winning run. Nothing else may differ from the normal task."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nablapo.config import resolve
from playgrad.engine import Engine
from playgrad.levels import Level
from playgrad.stability.arms import ARMS
from playgrad.transfer import DemoStartTask, EngineTask, demo, overrides, resolved_transfer
from scripts.official_nabla import CONFIG, ROOT

SCENE = "l/h2_car_ramp"
LENGTHS = {SCENE: 75, "l/h15_swing_up": 107}  # decisions the winning run needs


@pytest.mark.parametrize("SCENE", LENGTHS)
def test_only_the_training_starts_differ(SCENE):
    base = resolved_transfer(SCENE)[0]
    result = resolve(ROOT / CONFIG, [*overrides(SCENE), *ARMS["demo-starts"].overrides])
    assert {k for k in base.values if base.values[k] != result.values[k]} == {"task.family"}
    assert ARMS["demo-starts"].patches == ARMS["fp32-targets"].patches

    level = Level(SCENE)
    engine = object.__new__(Engine)  # no physics step
    engine.level, engine.model, engine.scene, engine.initial = level, level.model, level.scene, level.reset()
    engine.info, engine.products = dict(engine="forest", key="stub", built=False, com_words=0), jnp.zeros(level.model.npair, jnp.int32)
    task, plain = DemoStartTask(result.config.task), EngineTask(base.config.task)
    task.__dict__["physics"] = plain.__dict__["physics"] = engine
    key, n = jax.random.PRNGKey(0), 4096
    a, b = task.make_env().batch_reset(key, n), plain.make_env().batch_reset(key, n)
    same = lambda x, y: all(jax.tree.leaves(jax.tree.map(np.array_equal, x, y)))  # noqa: E731
    assert same(task.make_env(eval_mode=True).batch_reset(key, n), b)  # scored from the normal start

    run, t = demo(SCENE), np.asarray(a.ts.t)
    assert len(run["step"]) == LENGTHS[SCENE] and list(run["step"]) == list(range(len(run["step"])))
    normal = t == 0
    assert .48 < normal.mean() < .54 and set(t) == set(run["step"].tolist())
    np.testing.assert_array_equal(a.ts.qpos, run["q"][t])
    np.testing.assert_array_equal(a.ts.qvel, run["v"][t])
    np.testing.assert_array_equal(a.ts.aux["scene"]["distance"], run["distance"][t])
    assert same(jax.tree.map(lambda x: x[normal], a), jax.tree.map(lambda x: x[normal], b))
    changed = {jax.tree_util.keystr(k) for (k, x), y in zip(jax.tree_util.tree_flatten_with_path(a)[0], jax.tree.leaves(b)) if not np.array_equal(x, y)}
    assert changed == {".ts.qpos", ".ts.qvel", ".ts.warm", ".ts.t", ".ts.aux['scene']['distance']", ".ts.aux['scene']['score']"}
    env = task.make_env()
    assert not np.asarray(env.terminated(a) | env.truncated(a)).any()


def test_each_start_can_still_be_won():
    """A stored start and the rest of the controller's inputs reach the goal, so none is already lost after rounding to float32."""
    from types import SimpleNamespace

    from solutions.run import Layout, controller
    level, layout, code, run = Level(SCENE), Layout(SCENE), controller(SCENE), demo(SCENE)
    for k in range(0, len(run["step"]), 10):
        state = level.reset() | {n: x[k].tolist() for n, x in run.items()}
        memory = {"run": bool((run["q"][:k, 3 * level.slots[code.CAR]] > code.PARAMS["start"]).any())}
        while not (state["terminated"] or state["truncated"]):
            q = np.array([[*b["position"], b["rotation"]] for b in level.bodies], float)
            q[list(level.slots)] = np.reshape(state["q"], (-1, 3))
            state = level.step(state, code.act(0, q, 0 * q, layout, memory, SimpleNamespace(**code.PARAMS)))
        assert state["event"] == 1, k


def test_each_swing_up_start_can_still_be_won():
    """The same for Swing-Up. Its controller remembers which way it pushes, so its commands are taken from the whole run."""
    from types import SimpleNamespace

    from solutions.run import Layout, controller
    scene = "l/h15_swing_up"
    level, layout, code, run = Level(scene), Layout(scene), controller(scene), demo(scene)
    q, memory, commands = np.array([[*b["position"], b["rotation"]] for b in level.bodies], float), {}, []
    v, slots = np.zeros_like(q), list(level.slots)
    for t in range(len(run["step"])):
        q[slots], v[slots] = np.reshape(run["q"][t], (-1, 3)), np.reshape(run["v"][t], (-1, 3))
        commands.append(np.clip(code.act(t, q.copy(), v.copy(), layout, memory, SimpleNamespace(**code.PARAMS)), -1, 1) * layout.used)
    for k in range(0, len(commands), 10):
        state = level.reset() | {n: x[k].tolist() for n, x in run.items()}
        for u in [*commands[k:], *[commands[-1]] * 5]:
            if not (state["terminated"] or state["truncated"]):
                state = level.step(state, u)
        assert state["event"] == 1, k
