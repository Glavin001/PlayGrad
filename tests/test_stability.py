"""CPU plumbing of the ablation arms. The closed-form free step replaces NablaEngine. No learning claim."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from playgrad.stability import arms

CHILD = """
import sys, jax
from playgrad import transfer
from playgrad.planar import PlanarLevel
from scripts.planar_probe import diagnostic
def physics(self):
    e = diagnostic(PlanarLevel(self.cfg.env)); e.info = dict(engine="cpu", key="", built=False); return e
transfer.EngineTask.physics = property(physics)
from playgrad.stability.arms import ARMS
from playgrad.stability.run import main
small = ["learner.num_envs=16", "learner.window.horizon=4", "learner.targets.batch=64", "eval.every=0"]
own = [x.split("=")[0] for x in ARMS[sys.argv[1]].overrides]
main(sys.argv[1:], extra=[x for x in small if x.split("=")[0] not in own])
"""


TRIES = ("uncapped-noise-spread-tries", "tries-window32", "tries-replay", "tries-own-wins", "tries-mixed")


def train(arm, out, *flags, updates=6, scoring=False):
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": ".", "NABLAPO_JAX_CACHE": str(Path("runs/jax-test").resolve())}
    child = CHILD.replace("eval.every=0", "eval.every=2") if scoring else CHILD
    done = subprocess.run([sys.executable, "-c", child, arm, "s/h4_thrust_aim", str(out), f"--updates={updates}", *flags],
                          env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads((out / "arm.json").read_text())


def tensors(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files if k != "__meta__"}


def test_replacements_are_exact_and_leave_the_install_alone():
    for name in arms.ARMS:
        patched = arms.sources(name, probes=False)
        assert set(patched) == set(arms.ARMS[name].patches)
        for module, text in arms.sources(name).items():
            compile(text, module, "exec")
    assert not arms.sources("upstream", probes=False)
    with pytest.raises(RuntimeError, match="drift"):
        arms.rewrite("a a", (("a", "b"),))


@pytest.mark.parametrize("arm", TRIES)
def test_scoring_inside_training_accepts_every_training_game(arm, tmp_path):
    """The tests above switch NablaPO's own scoring off. A GPU run has it on at update 1,220, and a task with a larger game state failed there."""
    assert train(arm, tmp_path/"a", updates=2, scoring=True)["completed"]
    assert json.loads((tmp_path/"a/eval_bench_nominal.json").read_text())["results"].keys() == {"2"}


def test_observer_does_not_change_training(tmp_path):
    observed, plain = train("upstream", tmp_path/"a"), train("upstream", tmp_path/"b", "--plain")
    a, b = (tensors(p/"ckpt/full_000006.npz") for p in (tmp_path/"a", tmp_path/"b"))
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    assert observed["final_actor"] and not observed["patched"].keys() - {arms.TRAINER} and not plain["patched"]
    rows = [json.loads(x) for x in (tmp_path/"a/evidence.jsonl").read_text().splitlines()]
    assert [r["update"] for r in rows] == list(range(6)) and rows[0]["gradient"]["action_grad"] > 0
    assert rows[1]["regression_gap"] > 0  # bfloat16 storage
    gaps = np.array(rows[1]["gap_channels"])
    assert np.isclose(np.sqrt(np.mean(gaps ** 2)), rows[1]["regression_gap"], rtol=1e-4)
    assert np.isclose(np.mean(rows[1]["saturated_channels"]), rows[1]["saturated"], atol=1e-6)


@pytest.mark.parametrize("arm", [a for a in arms.ARMS if a not in ("upstream", "frozen-norm")])
def test_arm_changes_only_its_variable(arm, tmp_path):
    report = train(arm, tmp_path/arm)
    assert report["completed"] and len([k for k in report["config_changes"] if k.startswith("learner.targets.step")]) == (
        arm == "half-step")
    rows = [json.loads(x) for x in (tmp_path/arm/"evidence.jsonl").read_text().splitlines()]
    final = tensors(tmp_path/arm/"ckpt/full_000006.npz")
    stale = not np.array_equal(final["actor_ema/['obs_norm'][0]"], final["cnorm/[0]"])
    assert stale == (arm == "sync-ema")
    assert (rows[-1]["regression_gap"] == 0) == (arm in ("fp32-targets", "full-precision", "rounded-policy", "demo-starts", "demo-starts-noise", "demo-starts-ppo-settings",
                                                         "demo-starts-ppo-uncapped", "demo-starts-ppo-trial",
                                                         "demo-starts-uncapped", "demo-starts-noise-uncapped", "normal-starts-ppo-uncapped", "uncapped", "uncapped-noise", "uncapped-noise-spread", *TRIES, "cap2-noise-spread", "cap-noise", "thruster-slope"))
    if arm in ("demo-starts-noise", "demo-starts-noise-uncapped", "uncapped-noise", "uncapped-noise-spread", *TRIES, "cap2-noise-spread"):
        assert report["config_changes"]["learner.window.act_noise"] == [.2, .8]
        assert {k for k in report["config_changes"] if k.startswith("learner")} <= {"learner.window.act_noise", "learner.window.horizon", "learner.num_envs", "learner.targets.batch"} | (
            {k for k in report["config_changes"] if k.startswith("learner.collector")} if arm == "tries-replay" else set()) | (
            {"learner.targets.action_bound"} if "uncapped" in arm or arm in TRIES or arm == "cap2-noise-spread" else set())
    raised = arm.endswith("uncapped") or arm in ("demo-starts-ppo-trial", "uncapped-noise", "uncapped-noise-spread", *TRIES)
    assert report["config_changes"].get("learner.targets.action_bound") == ([1., 3.] if raised else [1., 1.4] if arm == "cap-noise" else [1., 2.] if arm == "cap2-noise-spread" else None)
    assert ("task.family" in report["config_changes"]) == (arm.startswith("demo-starts") or arm in ("centered-inputs", "thruster-slope", "uncapped-noise-spread", *TRIES, "cap2-noise-spread"))
    if "-ppo-" in arm:
        learner = {k: v[1] for k, v in report["config_changes"].items() if k.startswith("learner")}
        assert learner["learner.window.act_noise"] == .8 and learner["learner.gamma"] == .995 and learner["learner.critic.lam"] == .9
        assert not final["cnorm/[0]"].any() and (final["cnorm/[1]"] == 1).all() and all(r["clip"][2] == 0 for r in rows)
        assert [final[f"actor/['net'][{i}][0]"].shape[-2 if i else 1:] for i in range(7)] == [(128,), *[(128, 128)] * 5, (128, 6)]
    if arm == "no-critic":
        assert rows[0]["gradient"]["critic_grad"] == 0
