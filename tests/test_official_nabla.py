"""Pinned default and loader checks. No GPU, simulator, training, or network."""

import json
import shutil

import numpy as np
import pytest

from scripts import official_nabla as bench
from scripts import official_nabla_audit as audit


@pytest.mark.parametrize("task", bench.TASKS)
def test_resolves_official_unmodified_task_only(task, tmp_path):
    from nablapo.config import resolve

    dest = tmp_path / "deferred"
    command = bench.argv(task, dest)
    assert command[1:3] == ["-m", "nablapo.cli.train"]
    assert command[4:6] == ["--out", str(dest)]
    if task == "cheetah-run":
        assert not command[6:]
    else:
        assert command[6:] == ["--set", f"task.env={task}"]
    assert not dest.exists()
    loaded = resolve(command[3], command[7:])
    archived = bench.read(audit.OUT / "audit.json")
    settings = archived["settings"][task]
    snapshot = audit.OUT / settings["resolved"]
    assert bench.digest(snapshot) == settings["sha256"]
    assert resolve(snapshot).values == loaded.values
    cfg = loaded.config
    assert len(loaded.values) == 166 and not loaded.techniques
    assert cfg.task.env == task and cfg.task.clamp_grad == "ste"
    assert cfg.run.updates * cfg.learner.num_envs * cfg.learner.window.horizon == 99_999_744
    assert (cfg.run.seed, cfg.eval.actor, cfg.learner.actor.precision) == (0, "ema", "tf32")
    assert (cfg.learner.optim.lr, cfg.learner.targets.lr, cfg.learner.targets.steps) == (
        2e-4,
        6e-4,
        8,
    )
    assert (cfg.learner.window.cot_clip, cfg.learner.targets.clip) == (0, 3)
    assert (cfg.eval.protocol, cfg.eval.every) == ("bench_nominal", 1220)


def test_archive_and_all_setting_sources(tmp_path):
    expected, proto, records = audit.released_records(tmp_path)
    saved = bench.read(audit.OUT / "audit.json")
    assert saved["nominal"] == proto and proto["envs"] == 128 and proto["seed"] == 1
    assert saved["settings"] == records
    assert (tmp_path / "settings.md").read_bytes() == (audit.OUT / "settings.md").read_bytes()
    assert len(expected.values) == (tmp_path / "settings.md").read_text().count("| `") // 2
    assert audit.sources() == saved["references"]
    assert saved["references"]["paper_table_26_manual"]["cartpole-swingup_sparse"][
        "fixed_mean_sd"
    ] == [0, None]
    assert not saved["references"]["preview_published"]
    assert bench.digest(bench.ROOT / bench.DMC) == bench.SHA[bench.DMC]
    smoke = bench.smoke_plan(tmp_path / "verify.json")
    assert (
        "--strict" in smoke["argv"]
        and smoke["env"]["NABLAPO_VERIFY_CONFIGS"] == "bench/default.toml"
    )


def test_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="unknown bench"):
        bench.argv("cartpole-swingup-sparse", tmp_path)
    for f in (bench.CONFIG, bench.PROTOCOL):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bench.ROOT / f, tmp_path / f)
    assert not (tmp_path / ".git").exists()
    bench.argv("cheetah-run", tmp_path / "out", tmp_path)
    with (tmp_path / bench.CONFIG).open("a") as f:
        f.write("\n# drift\n")
    with pytest.raises(ValueError, match="differs"):
        bench.argv("cheetah-run", tmp_path / "out", tmp_path)
    with pytest.raises(ValueError, match="changed training settings"):
        bench.verify_run("cheetah-run", audit.CONTROL)


def test_archived_control_and_export():
    control = audit.control_check(bench.recipe("cheetah-run")[0])
    assert control["identical"] == 161
    assert set(control["differences"]) == {
        "run.updates",
        "run.log_every",
        "run.ckpt_every",
        "run.full_ckpt_every",
        "eval.every",
    }
    assert control["export"]["max_abs_action_error"] < 1e-4
    assert (
        control["export"]["ema_sha256"]
        == bench.read(audit.OUT / "audit.json")["archived_control"]["export"]["ema_sha256"]
    )


def test_changed_light_ema_rejected(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for f in ("DONE", "policy_spec.json", "ckpt/full_000032.npz"):
        shutil.copyfile(audit.CONTROL / f, tmp_path / f)
    with np.load(audit.CONTROL / "ckpt/actor_000032.npz") as light:
        arrays = dict(light)
    arrays["actor/['obs_norm'][0]"][0] += 1
    np.savez(ckpt / "actor_000032.npz", **arrays)
    with pytest.raises(ValueError, match="invalid EMA tensor"):
        bench.final_actor("cheetah-run", tmp_path)


def test_receipt_cadence_and_final_eval(tmp_path):
    """Ephemeral schema fixture only. No simulation or training."""
    from nablapo.config import write_record
    from nablapo.core import checkpoint

    task = "cheetah-run"
    res, proto = bench.recipe(task)
    write_record(res, tmp_path)
    n = res.config.run.updates
    (tmp_path / "DONE").write_text(str(n))
    shutil.copyfile(audit.CONTROL / "policy_spec.json", tmp_path / "policy_spec.json")
    run = bench.jsonl(audit.CONTROL / "run.jsonl")[0]
    run["budget"]["updates"] = n
    (tmp_path / "run.jsonl").write_text(json.dumps(run))
    row = bench.jsonl(audit.CONTROL / "log.jsonl")[0]
    (tmp_path / "log.jsonl").write_text(
        "\n".join(
            json.dumps({**row, "update": u, "env_steps": (u + 1) * bench.BATCH})
            for u in range(0, n, res.config.run.log_every)
        )
    )
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    steps = [*range(0, n, 1220), n]
    results = {}
    for u in steps:
        meta = {"update": u, "env_steps": u * bench.BATCH, "actor": "ema"}
        checkpoint.save(ckpt / f"actor_{u:06}.npz", {"actor": {"fake_tensor": np.array([u])}}, meta)
        if u:
            results[str(u)] = {
                "actor": "ema",
                "update": u,
                "episodes": 128,
                "return": 0.0,
                "return_std": 0.0,
                "alive_frac": 1.0,
                "wall_s": 0.0,
                "seconds": 0.0,
            }
    checkpoint.save(
        ckpt / f"full_{n:06}.npz",
        {"actor_ema": {"fake_tensor": np.array([n])}},
        {**meta, "n_ema": n},
    )
    path = tmp_path / "eval_bench_nominal.json"
    payload = {"clips": [task], "protocol": proto, "results": results}
    path.write_text(json.dumps(payload))
    result = bench.verify_run(task, tmp_path)
    assert (
        result["evaluations"] == 21 and result["light_checkpoints"] == 22 and result["logs"] == 1221
    )
    results.pop(str(n))
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="evaluation cadence"):
        bench.verify_run(task, tmp_path)
