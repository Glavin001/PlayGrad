"""Check the pinned L-level specialist recipes and the narrow Gaussian metric adapter."""

import subprocess
from pathlib import Path

import pytest

from playgrad.files import read, sha
from scripts.kinetix_family_ppo import LEVELS, PROFILES, SOURCE, overrides
from scripts.official_kinetix import PINS, launch_environment

REPORT = Path("reports/official/families/ppo")


def test_profiles_and_budgets():
    audit = read(REPORT / "settings.json")
    original = read("reports/official/kinetix/release/ppo-list-l.json")
    assert audit["kinetix_lock_sha256"] == sha("locks/kinetix-linux-aarch64.txt")
    for path, expected in audit["source_sha256"].items():
        assert sha(SOURCE / path) == expected
    assert set(audit["profiles"]) == set(PROFILES)
    assert len(set(LEVELS)) == 9
    budget = audit["training_only"]
    assert budget["actions_per_rollout"] == 2048 * 64
    assert budget["updates_per_level"] == 81920
    assert budget["actions_per_level"] == 2048 * 64 * 81920 == 10737418240
    assert budget["adam_steps_per_level"] == 32 * 8 * 81920
    assert budget["checkpoint_blocks_per_level"] == 160
    assert budget["evaluations_per_level"] == 1280
    assert budget["actions_per_profile"] == 9 * 10737418240
    for profile, evidence in audit["profiles"].items():
        template = evidence["example"]
        assert template["revision"] == PINS["release"]
        assert set(evidence["scenes"]) == set(LEVELS)
        for level, row in evidence["scenes"].items():
            scene = SOURCE / "kinetix/levels" / (level + ".json")
            assert sha(scene) == row["sha256"] == read("locks/inventory.json")["level_files"][level + ".json"]
            assert row["argv"] == overrides(level, profile)
            assert set(row["normalized_delta"]) <= {"train_levels_list", "eval_levels", "hash"}
            config = template["normalized"] | row["normalized_delta"]
            assert config["train_levels_list"] == config["eval_levels"] == [level + ".json"]
            assert config["env_size_name"] == "l"
            assert config["train_level_mode"] == "list"
            assert config["static_env_params"] == read(scene)["static_env_params"]
            assert not config["dummy_env"]
            common = {k for k in config if config[k] != original["normalized"][k]}
            assert common <= {
                "train_levels_list", "eval_levels", "num_eval_levels", "hash", "group",
                "run_name", "env_name", "observation_type", "observation_type_str",
                "action_type", "action_type_str", "dense_reward_scale", "env_params",
            }
            if profile == "upstream":
                assert common <= {"train_levels_list", "eval_levels", "num_eval_levels", "hash"}
                assert config["env_params"]["dense_reward_scale"] == 0.2
            else:
                assert config["env_params"] == read(scene)["env_params"]
                assert config["action_type_str"] == "continuous"
                assert config["observation_type_str"] == "symbolic_flat"


def test_scope():
    with pytest.raises(ValueError):
        overrides("s/h4_thrust_aim")
    with pytest.raises(ValueError):
        overrides("l/h4_cartpole", "mini")


def test_gaussian_metric_is_auxiliary():
    python, env = launch_environment("release")
    subprocess.run([python, "-c", """
import jax
import jax.numpy as jnp
import numpy as np
import distrax
from reference.kinetix_family_ppo import gaussian_metrics
cls = distrax.MultivariateNormalDiag
assert not hasattr(cls, "entropy_disentangled")
def objective(x):
    p = cls(jnp.zeros((1,2,6)), jnp.exp(x))
    return p.entropy().mean() + p.log_prob(jnp.ones((1,2,6))).mean()
x = jnp.arange(6) / 5.
before = jax.value_and_grad(objective)(x)
with gaussian_metrics():
    p = cls(jnp.zeros((1,2,6)), jnp.exp(x))
    parts = p.entropy_disentangled()
    assert parts.shape == (1,2,6)
    np.testing.assert_allclose(parts[0,0], x + .5*jnp.log(2*jnp.pi*jnp.e), atol=1e-6)
    np.testing.assert_allclose(parts.sum(-1), p.entropy(), atol=1e-5)
    after = jax.value_and_grad(objective)(x)
    for a,b in zip(before, after):
        np.testing.assert_array_equal(a,b)
assert not hasattr(cls, "entropy_disentangled")
"""], env=env, check=True, timeout=40)


@pytest.mark.parametrize("profile", PROFILES)
def test_full_shape_and_real_forward_only(profile):
    shape = read(REPORT / f"shape-{profile}.json")
    forward = read(REPORT / f"forward-{profile}.json")
    assert shape["mode"] == "jax.eval_shape"
    assert shape["parameters"] == forward["parameters"] > 0
    assert bool(shape["unadapted_error"]) == shape["gaussian_metric_adapter"] == (profile == "matched")
    assert shape["metric_shapes"]["returned_episode_solved"] == [160, 512]
    assert shape["rollout_observations_bytes"] == 64 * shape["observation_batch_bytes"]
    assert forward["batch_size"] == 2048 and forward["trainer_updates_executed"] == 0
    assert set(forward["scenes"]) == set(LEVELS)
    assert len({r["obs_sha256"] for r in forward["scenes"].values()}) == len(LEVELS)
    for row in forward["scenes"].values():
        assert row["steps_per_env"] == 1
        assert row["action_shape"] == [2048, 6]
        assert len(row["valid_action_mask"]) == len(row["first_action"]) == 6
        assert row["next_obs_sha256"] != row["obs_sha256"]
        assert row["entropy_sum_max_error"] < 1e-5
