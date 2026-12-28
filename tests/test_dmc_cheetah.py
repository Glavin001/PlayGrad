"""Verify the original Cheetah control report and matching checkpoint provenance."""
from pathlib import Path

import numpy as np

from playgrad.files import read, sha
from reference.dmc_cheetah import EPISODES, SEED, UPDATES

CONTROL = Path("reports/modal/h4-control-002/control")


def test_original_control_is_paired_and_complete():
    report = read("reports/dmc-cheetah.json")
    assert report["task"] == "cheetah-run" and report["backend"] == "dm_control"
    assert report["checker_sha256"] == sha("upstream/NablaPO/tools/check_bench_policies.py")
    assert report["policy_sha256"] == sha(CONTROL / "policy_spec.json")
    assert report["source_lock_sha256"] == sha("locks/sources.txt")
    assert report["episodes"] == EPISODES == 10 and report["seed"] == SEED == 12345
    assert report["task_seeds"] == list(range(12345000, 12345010))
    assert tuple(s["update"] for s in report["stages"]) == UPDATES == (0, 16, 32)
    for row in report["stages"]:
        assert row["actor"] == "ema"
        assert row["checkpoint_sha256"] == sha(CONTROL / f"ckpt/actor_{row['update']:06d}.npz")
        assert row["decisions"] == 1000 * EPISODES
        assert row["max_inference_error"] < 1e-5
        values = np.asarray(row["returns"])
        assert values.shape == (10,) and (values >= 0).all() and (values <= 1000).all()
        np.testing.assert_allclose([values.mean(), values.std()], [row["mean_return"], row["std_return"]])
    gain = np.subtract(report["stages"][-1]["returns"], report["stages"][0]["returns"])
    assert report["improved"] == np.sum(gain > 0) == 10
    np.testing.assert_allclose(report["paired_gain"], gain.mean())


def test_original_and_engine_replays_use_same_endpoint_weights():
    report = read("reports/dmc-cheetah.json")
    nominal = read("reports/modal/h4-control-003/control/eval_bench_nominal.json")
    assert nominal["protocol"]["envs"] == 128
    for stage in (report["stages"][0], report["stages"][-1]):
        endpoint = nominal["results"][str(stage["update"])]
        assert endpoint["provenance"]["checkpoint_sha256"] == stage["checkpoint_sha256"]
