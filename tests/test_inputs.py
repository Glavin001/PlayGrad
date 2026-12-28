from collections import namedtuple
import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from nablapo.config import resolve
from nablapo.tasks.api import SamplerSpace

from playgrad import inputs
from playgrad.inputs import bf16, check
from scripts.official_nabla import ROOT


def test_rounding_matches_jax():
    x = np.concatenate([np.random.default_rng(0).normal(size=5000) * 7, [5.2, -4.8, 0., 1.]]).astype(np.float32)
    np.testing.assert_array_equal(bf16(x), np.asarray(jax.lax.reduce_precision(x, 8, 7)))


def test_fixed_inputs_are_the_problem():
    varying = np.random.default_rng(1).normal(size=(500, 5))
    safe = check(varying)
    exact = check(np.concatenate([varying, np.full((500, 3), 1.5)], 1))  # 1.5 survives rounding
    bad = check(np.concatenate([varying, np.full((500, 3), 5.2)], 1))
    assert safe["ratio"] < .01 and exact["ratio"] < .01 and exact["never_change"] == 3
    assert bad["never_change_and_rounded"] == 3 and bad["ratio"] > 1


TS, State = namedtuple("TS", "qpos qvel"), namedtuple("State", "ts index")


class Env:
    """Four inputs that vary and one that never does."""
    obs = SimpleNamespace(hist_dim=5, goal_dim=0, decoder_tail=0)
    action_dim = 1

    def __init__(self, constant):
        self.constant = constant

    def batch_reset(self, key, n):
        return State(TS(jnp.zeros((n, 2)), jnp.zeros((n, 2))), jnp.zeros(n))

    def policy_obs(self, s, key=None):
        x = jnp.concatenate([s.ts.qpos, s.ts.qvel, jnp.full((len(s.ts.qpos), 1), self.constant)], 1)
        return x, x[:, :0]

    def reset(self, key, start):  # one environment, for tasks with a library
        return State(TS(*jax.random.normal(key, (2, 2))), start)

    def tables(self):
        return {}

    def bind(self, tables):
        return self

    critic_obs = terminated = truncated = hazard_features = reward = restore = step = lambda self, *a: 0.


class Library(Env):
    def policy_obs(self, s, key):
        return jnp.concatenate([s.ts.qpos, s.ts.qvel]), jnp.full(1, self.constant)


def built(env, kind="env"):
    return SimpleNamespace(env=env, space=SamplerSpace(kind, 4, valid=np.ones(4, bool)), record={})


def config(name, *extra):
    return resolve(ROOT / "configs" / name, list(extra)).config


MLP, HUMANOID = SimpleNamespace(actor_family="mlp"), SimpleNamespace(actor_family="enc_dec")


def test_guard_speaks_up_only_when_the_learner_rounds(monkeypatch, recwarn):
    c = config("bench/default.toml")
    assert inputs.copies_are_rounded()  # the installed release
    assert not inputs.guard(built(Env(1.5)), c, MLP)["distorted"] and not recwarn
    with pytest.warns(UserWarning, match="1 of 5 inputs never change"):
        assert inputs.guard(built(Env(5.2)), c, MLP)["distorted"]
    with pytest.raises(ValueError, match="distorted"):
        inputs.guard(built(Env(5.2)), c, MLP, strict=True)
    monkeypatch.setattr(inputs, "copies_are_rounded", lambda: False)
    assert not inputs.guard(built(Env(5.2)), c, MLP, strict=True)["distorted"]


@pytest.mark.parametrize("name", ["bones_seed_tracking.toml", "lafan1_tracking.toml", "demos/joystick_early.toml",
                                  "demos/terrain_minimal.toml", "demos/hoi_box.toml", "demos/joint_joystick_lafan1.toml"])
def test_every_released_humanoid_recipe_is_safe(name, recwarn):
    cfg = config(name)
    report = inputs.guard(built(Library(5.2), "library"), cfg, HUMANOID, strict=True)
    assert not report["scaled_by_spread"] and not report["distorted"] and not recwarn


def test_humanoid_that_turns_scaling_on_is_caught():
    cfg = config("demos/joystick_early.toml", "learner.actor.input_ema=0.01")
    with pytest.warns(UserWarning, match="distorted"):
        assert inputs.guard(built(Library(5.2), "library"), cfg, HUMANOID)["distorted"]
    assert not inputs.guard(built(Library(1.5), "library"), cfg, HUMANOID)["distorted"]


def test_unreadable_task_does_not_pass_silently():
    with pytest.warns(UserWarning, match="could not check"):
        assert inputs.guard(built(object.__new__(type("Odd", (Env,), dict(batch_reset=None)))), config("bench/default.toml"), MLP)["distorted"] is None


def test_unscaled_rounding_is_bounded():
    x = np.random.default_rng(2).normal(size=(4000, 8)).astype(np.float32) * 10 ** np.random.default_rng(3).uniform(-4, 4, (4000, 8))
    assert np.max(np.abs(bf16(x) - np.float32(x)) / np.abs(np.float32(x))) <= 2 ** -8


def test_trainer_runs_the_check(monkeypatch):
    from nablapo.core.trainer import Trainer
    seen = {}
    monkeypatch.setattr(Trainer, "run", lambda self: seen.update(self.task.build({}).record))
    inputs.install()
    task = SimpleNamespace(actor_family="mlp", build=lambda ctx: built(Env(5.2)))
    with pytest.warns(UserWarning, match="distorted"):
        Trainer(config("bench/default.toml"), task, "unused").run()
    assert seen["inputs"]["distorted"]


@pytest.mark.parametrize("flags", [[], ["--full-precision"]])
def test_train_command(flags):
    code = ("import sys; from playgrad import inputs, train_any; import nablapo.cli.train as c; "
            "c.main = lambda a: print(a, inputs.copies_are_rounded()); train_any.main(sys.argv[1:])")
    out = subprocess.run([sys.executable, "-c", code, "x.toml", *flags], capture_output=True, text=True)
    assert out.stdout.strip() == f"['x.toml'] {not flags}", out.stderr[-2000:]
