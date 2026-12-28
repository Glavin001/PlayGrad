import json

import jax
import numpy as np
from nablapo.cli.train import main
from nablapo.core import checkpoint, critic
from nablapo.tasks import registry

from playgrad.files import read
from scripts.critic_replay import observe


def test_instrumentation_preserves_optimizer_and_actor(tmp_path):
    if "playgrad" not in registry.names():
        registry.register("playgrad", "playgrad.nabla:PlayGradTask")

    def train(path):
        main(["configs/small.toml", "--out", str(path), "--set", "run.seed=92",
              "run.updates=4", "run.full_ckpt_every=2", "run.log_every=1",
              "learner.targets.batch=16", "learner.num_envs=16"])
        return checkpoint.read(path/"ckpt/full_000004.npz")[0]

    expected = train(tmp_path/"reference")
    run = tmp_path/"measured"
    with observe(run, (2, 4)):
        actual = train(run)
    assert expected.keys() == actual.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
    rows = read(run/"gradients.json")["rows"]
    with np.load(run/"windows.npz") as tape:
        assert tape["key"].shape == (4,2)
        assert tape["hist"].shape == (4,1,16,2)
        np.testing.assert_allclose(np.linalg.norm(tape["grad_a"].reshape(4,-1),axis=1),
                                   [r["action_gradient_l2"] for r in rows],rtol=1e-6)
    logs = [json.loads(x) for x in (run/"log.jsonl").read_text().splitlines()]
    assert (run/"ckpt/full_000002.npz").exists()
    for row, log in zip(rows, logs, strict=True):
        assert row["regression_loss"] == log["grad_norm"]
        assert row["action_gradient_l2"] > 0
        assert len(row["regression_gradient_l2"]) == 4
        assert min(row["regression_gradient_l2"]) > 0


def test_td_lambda_does_not_leak_resets():
    # At t=1 a win and a timeout respectively. Following reset reward must affect neither.
    r = np.float32([[.2, .2], [1., .1], [100., 100.]])
    term = np.array([[False, False], [True, False], [False, False]])
    done = term.copy()
    done[1,1] = True
    v2 = np.float32([[.3, .3], [9., .4], [.7, .7]])
    y = np.asarray(critic.td_lambda(*map(jax.numpy.asarray, (r,term,done,v2)), .99, .95))
    mid = np.array([1., .1 + .99*.4])
    np.testing.assert_allclose(y, [.2 + .99*(.05*.3 + .95*mid), mid, [100+.99*.7]*2], rtol=1e-6)


def test_isolated_critic_bundle(tmp_path, monkeypatch):
    import pytest
    from types import SimpleNamespace
    from playgrad import handoff
    from scripts.modal_run import verify
    root = tmp_path/"bundle"
    monkeypatch.setattr(handoff, "read", lambda p: {"source_sha256": handoff.tree_hash()}
                        if str(p)=="reports/phase1.json" else read(p))
    handoff.bundle(root, critic_replay=True)
    args = SimpleNamespace(bundle=root, max_run_seconds=600, max_gpu_seconds=600, check="critic-replay",
                           backend="modal", gpu="L4", out=tmp_path/"plan.json", engine="candidate")
    handoff.plan(args)
    job = verify(root, read(args.out))
    assert job["check"]=="critic-replay"
    args.check="critic-lr"
    handoff.plan(args)
    assert verify(root,read(args.out))["check"]=="critic-lr"
    args.check = "native-nablapo"
    with pytest.raises(ValueError, match="critic-replay"):
        handoff.plan(args)
    with pytest.raises(ValueError, match="native h4"):
        handoff.manifest(critic_replay=True, ppo_replay=True)


def test_precision_snapshot_bundle(tmp_path, monkeypatch):
    import pytest
    from types import SimpleNamespace
    from playgrad import handoff
    from scripts.modal_run import verify
    root = tmp_path/"bundle"
    monkeypatch.setattr(handoff, "read", lambda p: {"source_sha256": handoff.tree_hash()}
                        if str(p)=="reports/phase1.json" else read(p))
    handoff.bundle(root, critic_precision=True)
    args = SimpleNamespace(bundle=root, max_run_seconds=600, max_gpu_seconds=600, check="critic-precision",
                           backend="modal", gpu="L4", out=tmp_path/"plan.json", engine="candidate")
    handoff.plan(args)
    job = verify(root, read(args.out))
    assert job["check"]=="critic-precision"
    source = root/"reports/modal/critic-replay-001"
    assert (source/"task/windows.npz").is_file()
    assert all((source/f"task/ckpt/full_{i:06d}.npz").exists() for i in range(128,144))
    assert len(list((source/"directions").glob("*.npz")))==18
    assert not (source/"app.json").exists()
    with pytest.raises(ValueError,match="isolated"):
        handoff.manifest(critic_replay=True,critic_precision=True)


def test_rate_intervention_is_one_override(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from scripts import critic_replay
    calls = []
    monkeypatch.setattr(critic_replay, "observe",lambda p:nullcontext())
    monkeypatch.setattr(critic_replay.native_trial,"learn",lambda args:calls.append(args))
    monkeypatch.setattr(critic_replay.native_trial,"run",
        lambda name,path:critic_replay.native_trial.learn(["config","run.full_ckpt_every=256","run.seed=92"]))
    critic_replay.run(tmp_path)
    critic_replay.run(tmp_path,smaller_rate=True)
    assert calls[0]==["config","run.full_ckpt_every=1","run.seed=92"]
    assert calls[1]==calls[0]+["learner.targets.lr=0.0006"]


def test_lr_comparison_endpoints():
    from pathlib import Path
    from scripts.lr_comparison import summary
    result = summary(Path("reports/modal/critic-replay-001/task"),Path("reports/critic-audit/dense.json"))
    assert result["grid"]==[8,0,0,0,27,0,0,0,17]
    assert result["longest"]==20 and result["zero"]==182
