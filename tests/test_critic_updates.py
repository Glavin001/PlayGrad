import numpy as np
from playgrad.files import read, write
from scripts.critic_updates import ARMS, RUN, run
from reference.critic_updates import load


def test_one_step_reuses_frozen_optimizer_and_normalizer(tmp_path):
    from pathlib import Path
    import pytest
    source = Path("reports/critic-direction")
    run(RUN,source,tmp_path,[256])
    out = tmp_path/"updates_000256.npz"
    record = read(out.with_suffix(".json"))
    assert record["gradient"] == "cpu_unclipped_fd"
    assert set(record["steps"]) == set(ARMS)-{"base"}
    assert all(s["parameter_step_l2"]>0 for s in record["steps"].values())
    params,norm=load(out)
    with np.load(RUN/"ckpt/full_000256.npz") as ref:
        for i, pair in enumerate(params):
            for j,array in enumerate(pair):
                np.testing.assert_array_equal(array[0],ref[f"actor/['net'][{i}][{j}]"])
        for i,v in enumerate(norm):
            assert v.shape==(5,4)
            np.testing.assert_array_equal(v[0],ref[f"actor/['obs_norm'][{i}]"])
    assert any(np.any(v[1]!=v[2]) for pair in params for v in pair)
    write(out.with_suffix(".json"),dict(record,sha256="mismatch"))
    with pytest.raises(ValueError,match="mismatch"):
        load(out)


def test_per_update_tape_replays_exact_actor_steps(tmp_path):
    import jax.numpy as jnp
    from unittest.mock import patch
    from closed_trainer import Double
    from playgrad import gpu_task
    from scripts.critic_replay import native_trial, observe
    from scripts.replay_regression import replay

    class WiringOnly(Double):
        def step(self, state, action):
            nxt = super().step(state,action)
            return nxt._replace(reward=-jnp.square(action[:,4]-.25)+nxt.event)

    run_path = tmp_path/"task"
    learn = native_trial.learn

    def record_all(args):
        return learn(["run.full_ckpt_every=1" if x.startswith("run.full_ckpt_every=") else x for x in args])
    with patch.object(native_trial,"learn",record_all), patch.object(gpu_task,"require_cuda"), patch.object(gpu_task,"Engine",WiringOnly), \
            patch("nablaengine.jax_ffi.read_diagnostics", return_value={}), observe(run_path,(1,2,3,4)):
        native_trial.run("nablapo",run_path,updates=4,interval=1)
    replay(run_path,tmp_path/"replayed.json")
    result = read(tmp_path/"replayed.json")
    assert len(result["rows"])==4
    assert result["max_loss_error"]<1e-6
    assert result["max_weight_error"]<1e-6
    for r in result["rows"]:
        np.testing.assert_allclose(r["weights_delta"]+r["normalization_delta"], r["raw_delta"], atol=1e-6)
