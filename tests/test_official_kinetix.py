"""Guard effective Kinetix profiles without running training or requesting network access."""

from copy import deepcopy

import pytest

from playgrad.files import read
from scripts.official_kinetix import (
    BASE,
    check,
    compare,
    effective,
    verify_wrapper,
    wrapper_overrides,
)
from scripts.official_kinetix_settings import render


def recipe(version, name):
    return read(BASE / version / (name + ".json"))


def test_source_receipts_and_ledgers():
    check(BASE)
    assert render() == (BASE / "settings.md").read_text()
    for revision in ("tag", "release"):
        jobs = read(BASE / revision / "index.json")["jobs"]
        for name in ("ppo", "ppo-h4", "sfl", "plr-jaxued" if revision == "release" else "plr"):
            assert jobs[name]["exit"] == 0
            assert jobs[name]["command"].endswith("--cfg job")


@pytest.mark.parametrize("revision,budget", [("tag", 2**30), ("release", 10 * 2**30)])
def test_source_defaults_and_overrides(revision, budget):
    ppo = recipe(revision, "ppo")
    sfl = recipe(revision, "sfl")
    for item in (ppo, sfl):
        cfg = item["normalized"]
        assert cfg["lr"] == 5e-5 and cfg["clip_eps"] == 0.2 and cfg["max_grad_norm"] == 1
        assert cfg["num_train_envs"] == 2048 and cfg["num_minibatches"] == 32
        assert cfg["num_steps"] == (64 if item == ppo else 256)
        assert cfg["frame_skip"] == 2
        assert item["effective"]["training_decisions"] == budget
    assert [x[1] for x in sfl["origins"]["learning.num_steps"]] == [64, 256]
    assert recipe(revision, "sfl-m")["normalized"]["eval_num_attempts"] == 6
    assert recipe(revision, "sfl-l")["normalized"]["num_eval_levels"] == 40
    assert recipe(revision, "ppo-list-l")["normalized"]["num_eval_levels"] == (
        10 if revision == "tag" else 40
    )
    assert recipe(revision, "plr")["effective"]["training_decisions"] == budget * 500 // 512
    assert recipe(revision, "dr")["normalized"]["replay_prob"] == 0
    assert recipe(revision, "accel")["normalized"]["use_accel"]
    assert recipe(revision, "sfl-depth")["normalized"]["transformer_depth"] == 8


def test_sampler_and_cadence():
    tagged = recipe("tag", "sfl")["effective"]
    current = recipe("release", "sfl")
    assert tagged["selection_pool"] == 12288 and tagged["buffer_interval"] == 128
    assert (
        current["normalized"]["rollout_episodes"] == 10 and current["effective"]["rollout_episodes"] == 1
    )
    assert current["effective"]["selection_pool"] == 262144
    assert current["effective"]["buffer_interval"] == 1600
    assert current["effective"]["buffer_replacements"] == 13
    assert recipe("tag", "ppo")["effective"]["dense_progress_coefficient"] == 0.1
    assert recipe("release", "ppo-pixels")["normalized"]["num_train_envs"] == 512
    assert recipe("release", "offline-bc")["effective"]["optimizer_steps"] == 1310720
    broken = deepcopy(current["normalized"])
    broken["num_updates"] -= 1
    with pytest.raises(ValueError, match="whole evaluation blocks"):
        effective("release", "sfl", broken)


def test_h4_exploratory_and_frozen_scores():
    item = recipe("release", "h4-local")
    cfg = item["normalized"]
    assert len(wrapper_overrides()) == 7
    assert cfg["env_size_name"] == "m" and cfg["train_levels_list"] == ["s/h4_thrust_aim.json"]
    assert cfg["num_updates"] == cfg["checkpoint_save_freq"] == 32
    assert cfg["num_train_envs"] == 32 and cfg["num_minibatches"] == 4 and not cfg["use_wandb"]
    evidence = read(BASE / "evidence.json")
    for k, v in verify_wrapper(cfg).items():
        assert v == evidence["h4"][k]
    assert evidence["h4"]["first_peak"] == 5
    for key, value in [
        ("num_train_envs", 64),
        ("clip_eps", 0.02),
        ("env_size_name", "s"),
        ("num_minibatches", 32),
    ]:
        with pytest.raises(ValueError, match="resolved settings"):
            verify_wrapper(dict(cfg, **{key: value}))
    for agent, wins, legacy in [("sfl-paper", 311, True), ("sfl-1m-envs", 486, False)]:
        row = evidence["agents"][agent]
        assert row["model"]["legacy_entity_id"] is legacy
        assert row["scores"]["all"]["original_wins"] == wins
        assert row["scores"]["all"]["attempts"] == 1480
        with pytest.raises(ValueError, match="Changed checkpoint"):
            compare("checkpoint", row["checkpoint_hashes"], {})
