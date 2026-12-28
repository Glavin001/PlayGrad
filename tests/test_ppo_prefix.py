"""An interrupted Kinetix schedule must not silently become a shorter recipe."""

import pytest

from playgrad.files import read
from scripts.native_ppo_plan import decision_limit
from scripts.wandb_local import ppo_history


def test_longest_whole_rollout_under_transfer_budget():
    audit = read("reports/official/families/ppo/settings.json")["profiles"]["matched"]["example"]
    comparison = read("reports/official/results/transfer-cartpole-001/verified.json")
    cfg = audit["normalized"]
    count, _ = decision_limit(cfg, comparison["engine"])
    batch = cfg["num_train_envs"] * cfg["num_steps"]
    assert count * batch <= comparison["env_steps"] < (count + 1) * batch
    assert cfg["num_updates"] == 81920 and count == 762
    with pytest.raises(ValueError, match="Unmatched"):
        decision_limit(cfg, {"key":"wrong"})


def test_prefix_archive_protects_readouts_and_every_rollout():
    base = "reports/modal/kinetix-ppo-first-002/"
    cfg = read(base+"effective.json")
    data = read(base+"update.json")
    hashes = read(base+"receipt.json")["hashes"]
    data.update(stop_update=762, readout_interval=64, checkpoint_interval=512,
                history=[dict(update=i,step_seconds=1,elapsed_seconds=i+1,update_seconds_total=i,
                              completed_episode_means={"returned_episode_solved": 0.5})
                         for i in range(1,763)])
    for i in [*range(64,762,64),762]:
        data["checkpoints"].append(dict(data["checkpoints"][1],update=i,
            decisions=i*131072,optimizer_steps=i*256))
        hashes[f"model-{i}.msgpack"] = hashes["model-1.msgpack"]
        hashes[f"state-{i}.npz"] = hashes["state-1.npz"]
    _, rows = ppo_history(data, cfg, hashes)
    assert len(rows) == 763
    assert sum(r.get("checkpoint/full",0) for r in rows) == 14
    assert rows[2]["optimizer_steps"] == 512 and rows[-1]["decisions"] == 99876864
    assert rows[110]["train/returned_episode_solved"] == .5
    short = dict(data, history=data["history"][:64], source="original",
                 checkpoints=data["checkpoints"][:3], completed_updates=64, budget_exhausted=True)
    settings, partial = ppo_history(short, cfg, hashes)
    assert len(partial) == 65 and settings["budget_exhausted"]
    for bad in (dict(short, source="nablaengine"), dict(short, completed_updates=63),
                dict(short, budget_exhausted=False)):
        with pytest.raises(ValueError, match="Incomplete"):
            ppo_history(bad, cfg, hashes)
    data["history"][-1]["update"] = 0
    with pytest.raises(ValueError,match="telemetry"):
        ppo_history(data, cfg, hashes)
    data["checkpoints"].pop()
    with pytest.raises(ValueError,match="cadence"):
        ppo_history(data, cfg, hashes)


def test_replay_binds_to_receipt_and_never_repeats_same_actors(tmp_path):
    import shutil
    from pathlib import Path
    from scripts.modal_run import check_ppo_source, reserve

    root = Path("reports/modal")
    score = root/"kinetix-ppo-score-001"
    plan = read(score/"reservation.json")["plan"]
    check_ppo_source(root, plan)
    for name in (plan["official"]["source_run"], score.name):
        (tmp_path/name).mkdir()
        for file in ("receipt.json","reservation.json"):
            shutil.copyfile(root/name/file,tmp_path/name/file)
    with pytest.raises(RuntimeError,match="Duplicate"):
        reserve(tmp_path,"score-again",plan,30)
    plan["official"]["actors"][0]["sha256"] = "a" * 64
    with pytest.raises(ValueError,match="Invalid frozen"):
        check_ppo_source(tmp_path, plan)


def test_paired_backup_identifies_both_evaluators():
    from pathlib import Path
    from scripts.wandb_inventory import record

    row = record(Path("reports/modal/kinetix-ppo-first-002"))
    assert row["history"][1]["simulator/episode_returns"] != row["history"][1]["native/episode_returns"]
    assert row["history"][1]["native/wins"] == row["history"][1]["simulator/wins"] == 0


def test_original_plugin_versions_match_the_reference():
    from scripts.original_gpu import dependencies
    pins = dependencies()
    for key in ("jax","jaxlib","jax-cuda12-plugin","jax-cuda12-pjrt"):
        assert pins[key].split()[0] == key+"==0.9.0"
    assert "nablaengine" not in pins


def test_matched_family_caps_use_original_configs_and_release_targets():
    from scripts.native_ppo_plan import FAMILIES, matched_recipe
    from scripts.native_ppo_worker import TASKS
    from scripts.modal_run import TASKS as allowed
    from playgrad.files import sha
    assert tuple(FAMILIES) == TASKS == allowed["kinetix-jax2d-prefix"] == allowed["kinetix-ppo-prefix"]
    for task, label in FAMILIES.items():
        audit = matched_recipe(task)
        cfg = audit["normalized"]
        assert cfg["train_levels_list"] == cfg["eval_levels"] == [task+".json"]
        if label == "cartpole":
            continue
        ref = f"reports/modal/transfer-{label}-001/"
        lib = read(ref+"reservation.json")["plan"]["official"]["library"]
        key = lib.removesuffix(".so").split("_")[-1]
        assert decision_limit(cfg, {"key":key}, task) == (762, sha(ref+"bench/config.json"))
        with pytest.raises(ValueError,match="Unmatched"):
            decision_limit(cfg, {"key":"wrong"}, task)
    with pytest.raises(ValueError,match="Unsupported"):
        matched_recipe("l/mjc_hopper_easy")
