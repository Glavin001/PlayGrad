"""Offline integrity checks for the first native Cartpole PPO update."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from playgrad.files import read, sha
from scripts.kinetix_family_ppo import PROFILES, SOURCE, overrides
from scripts.official_kinetix import launch_environment

BASE = Path("reports/official/families/ppo")


@pytest.mark.parametrize("profile", PROFILES)
def test_update_and_evaluation_receipts(profile):
    root = BASE / f"first-{profile}"
    info = read(root / "update.json")
    reference = read(root / "original.json")
    forward = read(BASE / f"forward-{profile}.json")
    config = read(BASE / "settings.json")["profiles"][profile]["example"]["normalized"]
    assert info["level"] == reference["level"] == "l/h4_cartpole"
    assert info["profile"] == reference["profile"] == profile
    assert info["argv"] == overrides(info["level"], profile)
    assert info["source"] == reference["source"] == "original"
    assert info["trainer_sha256"] == sha(SOURCE / "experiments/ppo.py")
    assert info["schema_sha256"] == sha(root / "state_schema.json")
    assert info["platform"] == "cpu"
    assert info["num_train_envs"] == config["num_train_envs"] == 2048
    assert info["num_steps"] == config["num_steps"] == 64
    assert info["schedule_updates"] == config["num_updates"] == 81920
    assert info["rng_verified"]
    assert info["step_seconds"] > 0 and info["compile_seconds"] > 0
    assert info["decisions_per_second"] == pytest.approx(2048 * 64 / info["step_seconds"])
    assert info["projected_training_days"] == pytest.approx(81920 * info["step_seconds"] / 86400)
    assert reference["update_sha256"] == sha(root / "update.json")
    assert reference["attempts"] == config["eval_num_attempts"] == 20
    assert reference["steps"] == 256 and reference["evaluation_seed"] == 1
    assert reference["dense_reward_scale"] == config["env_params"]["dense_reward_scale"]
    start, end = info["checkpoints"]
    assert read(root / "initial.json")["checkpoints"] == [start]
    assert read(root / "compile.json")["compiled_bytes"] == info["compiled_bytes"]
    assert start["params_sha256"] == forward["initial_params_sha256"] != end["params_sha256"]
    assert start["rng"] != end["rng"]
    sample = start["next_action_sample"]
    first = forward["scenes"][info["level"]]
    for name in ("first_action", "first_log_prob", "first_value"):
        np.testing.assert_allclose(sample[name], first[name], rtol=1e-5, atol=1e-6)
    for index, (saved, frozen) in enumerate(zip(info["checkpoints"], reference["checkpoints"], strict=True)):
        assert saved["update"] == frozen["update"] == index
        assert saved["decisions"] == frozen["decisions"] == index * 131072
        assert saved["optimizer_steps"] == index * 256
        assert saved["next_action_sample"]["shape"] == [2048, 6]
        assert saved["bitwise_roundtrip"]
        assert saved["state_sha256"] == sha(root / f"state-{index}.npz")
        assert saved["params_sha256"] == sha(root / f"model-{index}.msgpack") == frozen["sha256"]
        assert 0 <= frozen["wins"] <= 20
        assert frozen["episode_solve_rates"] == pytest.approx(frozen["wins"] / 20)
        assert 1 <= frozen["episode_lengths"] <= 256
        assert np.isfinite(frozen["episode_returns"])


def test_model_matches_full_runner_and_generator():
    # Verify every exported weight independently, including critic branches.
    # Recreate the 64 action/step key pairs, 8 permutations and logging split
    # in the pinned original interpreter.
    python, env = launch_environment("release")
    subprocess.run([python, "-c", """
from pathlib import Path
from flax.serialization import msgpack_restore
import jax
import numpy as np
from playgrad.files import read

for profile in ("matched", "upstream"):
    path = Path("reports/official/families/ppo") / ("first-" + profile)
    names = read(path / "state_schema.json")
    rows = read(path / "update.json")["checkpoints"]
    for i, row in enumerate(rows):
        params = msgpack_restore((path / f"model-{i}.msgpack").read_bytes())
        pairs = jax.tree_util.tree_flatten_with_path(params)[0]
        assert len(pairs) == sum(name.startswith(".train_state.params[") for name in names)
        with np.load(path / f"state-{i}.npz", allow_pickle=False) as data:
            assert len(data.files) == row["runner_leaves"] == len(names)
            def get(name):
                return data["arr_" + str(names.index(name))]
            for k, x in pairs:
                leaf = get(".train_state.params" + jax.tree_util.keystr(k))
                assert leaf.dtype == x.dtype and leaf.shape == x.shape
                assert leaf.tobytes() == x.tobytes()
            assert get(".train_state.step") == get(".train_state.opt_state[1][0].count") == i * 256
            assert get(".update_step") == i
            assert (get(".env_state.timestep") == i * 64).all()
            np.testing.assert_array_equal(get(".rng"), row["rng"])
    key = np.asarray(rows[0]["rng"][0], np.uint32)
    for _ in range(2 * 64 + 8 + 1):
        key = jax.random.split(key)[0]
    np.testing.assert_array_equal(key, rows[1]["rng"][0])
"""], env=env, check=True, timeout=45)
