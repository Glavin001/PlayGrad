"""Random pushes that last. Only the command of replaced stretches may differ from the task with spread-out games. CPU, MuJoCo in place of the CUDA engine."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nablapo.config import resolve
from playgrad.engine import Engine
from playgrad.levels import Level
from playgrad.stability.arms import ARMS
from playgrad.transfer import LongTriesTask, MixedTriesTask, SpreadStartTask, overrides, resolved_transfer
from scripts.official_nabla import CONFIG, ROOT


@pytest.mark.parametrize("scene", ("l/h15_swing_up", "l/h2_car_ramp", "l/car_swing_around"))
def test_only_replaced_commands_differ(scene):
    resolved_transfer(scene)
    new, old = (resolve(ROOT / CONFIG, [*overrides(scene), *ARMS[a].overrides]) for a in ("uncapped-noise-spread-tries", "uncapped-noise-spread"))
    assert {k for k in old.values if old.values[k] != new.values[k]} == {"task.family"}
    assert ARMS["uncapped-noise-spread-tries"].patches == ARMS["uncapped-noise-spread"].patches

    level, sent = Level(scene), []
    engine = object.__new__(Engine)
    engine.level, engine.model, engine.scene, engine.initial = level, level.model, level.scene, level.reset()
    engine.info, engine.products = dict(engine="forest", key="stub", built=False, com_words=0), jnp.zeros(level.model.npair, jnp.int32)
    task, plain = LongTriesTask(new.config.task), SpreadStartTask(old.config.task)
    task.__dict__["physics"] = plain.__dict__["physics"] = engine
    a, b, n, key = task.make_env(), plain.make_env(), 4096, jax.random.PRNGKey(0)
    assert type(task.make_env(eval_mode=True)) is type(b)  # scores never use it

    def physics(state, action):  # records what the physics receives, and moves the clock
        sent.append(action)
        return state._replace(ep=state.ep + 1, scene=state.scene._replace(step=state.scene.step + 1))
    a.task.bridge.batch_step = b.task.bridge.batch_step = physics

    x, y = a.batch_reset(key, n), b.batch_reset(key, n)
    trial = x.ts.aux["trial"]
    bare = lambda s: s._replace(ts=s.ts._replace(aux={k: v for k, v in s.ts.aux.items() if k != "trial"}))  # noqa: E731
    same = lambda p, q: all(jax.tree.leaves(jax.tree.map(np.array_equal, p, q)))  # noqa: E731
    assert same(bare(x), y) and .47 < float((trial > 0).mean()) < .53
    for view in ("policy_obs", "critic_obs", "terminated", "truncated"):
        assert same(getattr(a, view)(x), getattr(b, view)(y))
    mine = jnp.float32(np.random.default_rng(0).uniform(-3, 3, (n, a.nu)))
    used, commands = [], []
    for t in range(120):
        sent.clear()
        x2, y2 = a.batch_step(x, mine), b.batch_step(y, mine)
        use = np.asarray(a.tried(x)[0])
        np.testing.assert_array_equal(np.asarray(sent[0])[~use], np.asarray(sent[1])[~use])
        assert same(a.reward(x, x2, mine), b.reward(y, y2, mine)) and same(x2.ts.aux["trial"], trial)
        used.append(use), commands.append(np.asarray(sent[0]))
        x, y = x2, y2
    used, commands = np.array(used), np.array(commands)
    assert not used[:, np.asarray(trial) == 0].any() and .45 < used[:, np.asarray(trial) > 0].mean() < .55
    for s in range(3):  # one command for a whole stretch, another one in the next
        block = slice(40 * s, 40 * s + 40)
        assert (used[block] == used[40 * s]).all()
        assert (commands[block][:, used[40 * s]] == commands[40 * s][used[40 * s]]).all()
    both = used[0] & used[40]
    assert both.sum() > 300 and (commands[0][both] != commands[40][both]).any(-1).all()
    random = commands[0][used[0]]
    assert np.abs(random).max() <= 1 and abs(random.mean()) < .03 and abs(random.std() - 3 ** -.5) < .02

    # NablaPO's own scoring during training steps the task directly, without random pushes
    x = a.batch_reset(key, 64)
    sent.clear()
    direct = a.task.step(x.ts, mine[:64])
    assert jax.tree.structure(direct) == jax.tree.structure(x.ts) and np.array_equal(sent[0], mine[:64])
    slope = lambda u: a.batch_step(x, u) and sent[-1].sum()  # noqa: E731
    g = np.asarray(jax.grad(slope)(jnp.full((64, a.nu), .3)))
    use = np.asarray(a.tried(x)[0])
    assert (g[use] == 0).all() and (g[~use] == 1).all()


def test_mixed_lengths_change_only_the_length():
    scene = "l/h2_car_ramp"
    resolved_transfer(scene)
    new, old = (resolve(ROOT / CONFIG, [*overrides(scene), *ARMS[a].overrides]) for a in ("tries-mixed", "uncapped-noise-spread-tries"))
    assert {k for k in old.values if old.values[k] != new.values[k]} == {"task.family"} and ARMS["tries-mixed"].patches == ARMS["uncapped-noise-spread-tries"].patches
    level = Level(scene)
    engine = object.__new__(Engine)
    engine.level, engine.model, engine.scene, engine.initial = level, level.model, level.scene, level.reset()
    engine.info, engine.products = dict(engine="forest", key="stub", built=False, com_words=0), jnp.zeros(level.model.npair, jnp.int32)
    task = MixedTriesTask(new.config.task)
    task.__dict__["physics"] = engine
    env = task.make_env()
    state = env.batch_reset(jax.random.PRNGKey(0), 4096)
    trial = np.asarray(state.ts.aux["trial"])
    at = jax.jit(lambda t: env.tried(state._replace(ts=state.ts._replace(t=jnp.full(4096, t, state.ts.t.dtype)))))
    use, command = (np.array(x) for x in zip(*(at(t) for t in range(160))))
    assert not use[:, trial == 0].any() and .45 < use[:, trial > 0].mean() < .55
    for k, hold in enumerate((10, 20, 40, 80)):
        mine = (trial > 0) & (trial % 4 == k)
        assert .2 < mine.sum() / (trial > 0).sum() < .3
        c = command[:, mine]
        changed = (c[1:] != c[:-1]).any(-1)
        assert changed[hold - 1::hold].all() and changed.sum() == changed[hold - 1::hold].size  # a new draw exactly every `hold` decisions
