"""Offline, fixed Cartpole recovery test. Never publish a runner or start a trainer loop."""

import json
import os
import platform
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import jax
import numpy as np
from flax.serialization import from_bytes

from playgrad.files import read, sha
from reference import kinetix_family_update as hook
from scripts import wandb_backup as backup

FAMILY = Path("reports/official/families/ppo")
GPU = "kinetix-jax2d-prefix-001"
CPU = "cpu-kinetix-ppo-first-matched"
OUTPUT = Path(__file__).parent


def recover(archive, catalog, name, prefix, folder, indices):
    """Only extract expected files to fixed local names from a verified training bundle."""
    ledger = read("reports/wandb/" + catalog + ".json")
    entry, = [row for row in ledger["runs"] if row["id"] == name]
    assert ledger["verified"] is True
    assert backup.verify_bundle(archive, entry["sha256"]) == entry["files"]
    folder.mkdir()
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        assert manifest["id"] == name and manifest["format"] == "playgrad-training-v1"
        for file in ("update.json", "state_schema.json", *(f"state-{i}.npz" for i in indices),
                     *(f"model-{i}.msgpack" for i in indices)):
            (folder/file).write_bytes(z.read(str(prefix/file)))
    update = read(folder/"update.json")
    assert update["schema_sha256"] == sha(folder/"state_schema.json")
    assert update["trainer_sha256"] == sha("upstream/Kinetix/experiments/ppo.py")
    assert [c["update"] for c in update["checkpoints"]] == indices
    assert (update["level"], update["profile"], update["source"], update["jax"]) == (
        "l/h4_cartpole", "matched", "original", jax.__version__
    )
    return dict(id=name, version=entry["version"], manifest_sha256=entry["sha256"],
                files_verified=entry["files"], schema_sha256=update["schema_sha256"],
                update_sha256=sha(folder/"update.json")), update


def check_runner(folder, template, point):
    """Rehydrate every leaf, then independently substitute the frozen policy parameters."""
    i = point["update"]
    state_path, policy = folder/f"state-{i}.npz", folder/f"model-{i}.msgpack"
    assert sha(state_path) == point["state_sha256"] and sha(policy) == point["params_sha256"]
    state = hook.restore(template, folder, i)
    leaves = jax.tree.leaves(state)
    assert len(leaves) == point["runner_leaves"]
    with np.load(state_path, allow_pickle=False) as saved:
        for j, leaf in enumerate(leaves):
            assert leaf.tobytes() == saved[f"arr_{j}"].tobytes() and np.isfinite(leaf).all()
    assert int(state.update_step) == i
    assert int(state.train_state.step) == point["optimizer_steps"]
    adam = state.train_state.opt_state[1][0]
    assert int(adam.count) == int(state.train_state.step)
    assert np.asarray(state.rng).tolist() == point["rng"]
    params = from_bytes(template.train_state.params, policy.read_bytes())
    assert jax.tree.structure(params) == jax.tree.structure(state.train_state.params)
    for a,b in zip(jax.tree.leaves(params), jax.tree.leaves(state.train_state.params), strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    separate = state._replace(train_state=state.train_state.replace(params=params))
    actions, logp, value = observed = tuple(map(np.asarray, hook.sample(state)))
    for a,b in zip(observed, hook.sample(separate), strict=True):
        assert np.isfinite(a).all() and a.tobytes() == np.asarray(b).tobytes()
    recorded = point["next_action_sample"]
    assert list(actions.shape) == recorded["shape"]
    digest = sha256(actions.tobytes()).hexdigest()
    result = dict(
        update=i, optimizer_steps=int(adam.count), verified_leaves=len(leaves),
        params_sha256=sha(policy), state_sha256=sha(state_path),
        active_episode_lanes=int(np.count_nonzero(state.env_state.episode_lengths)),
        standalone_params_and_outputs_bitwise=True,
        cpu_action_sha256=digest, recorded_action_sha256=recorded["sha256"],
        all_actions_exact=digest == recorded["sha256"],
        first_lane_abs_delta=dict(
            action_max=float(np.max(np.abs(actions[0]-recorded["first_action"]))),
            log_probability=abs(float(logp[0])-recorded["first_log_prob"]),
            value=abs(float(value[0])-recorded["first_value"]),
        ),
    )
    print(folder.name, i, result["first_lane_abs_delta"], flush=True)
    return state, result


def audit(temp):
    if not __debug__ or jax.default_backend() != "cpu" or os.sched_getaffinity(0) != {0, 1, 2}:
        raise RuntimeError("Use the original CPU affinity with assertions enabled")
    # This GPU archive is a previously downloaded W&B artifact. No reads from reports/modal.
    gpu, gpu_data = recover(Path("runs/restore-"+GPU+"/training.zip"), "restored-"+GPU,
                            GPU, Path("reports/modal")/GPU, temp/"gpu", [0,1,64,128,192,256])
    # Do not read local CPU policy or live-state files, even when available.
    cpu, cpu_data = recover(Path("runs/restore-"+CPU+"/training.zip"), "restored-"+CPU,
                            CPU, FAMILY/"first-matched", temp/"cpu", [0,1])
    reference = read(FAMILY/"readout-check/update.json")
    assert reference["checkpoints"][:2] == cpu_data["checkpoints"]
    for key in ("schema_sha256", "argv", "trainer_sha256", "schedule_updates", "num_train_envs", "num_steps"):
        assert gpu_data[key] == cpu_data[key] == reference[key]

    step, template, cfg = hook.initialize("l/h4_cartpole", "matched")
    assert not cfg["rms_norm"] and cfg["num_updates"] == reference["schedule_updates"]
    schema, _ = hook.schema(template)
    groups = Counter(k.split("[")[0].split(".")[1] for k in schema)
    gpu["inference"] = [check_runner(temp/"gpu", template, p)[1] for p in gpu_data["checkpoints"]]
    state, restored = check_runner(temp/"cpu", template, cpu_data["checkpoints"][1])
    cpu["inference"] = restored
    assert restored["all_actions_exact"] and all(x == 0 for x in restored["first_lane_abs_delta"].values())
    assert restored["active_episode_lanes"] > 0

    # Use the exact update and compilation signature of the uninterrupted rehearsal.
    # Replace ALL initialized dynamic leaves with the restored state at update 1.
    print("Replaying CPU update 2", flush=True)
    compiled = step.lower(template, None).compile()
    after, metrics = jax.block_until_ready(compiled(state, None))
    np.testing.assert_array_equal(after.rng, hook.advance(state.rng, cfg))
    out = temp/"continued"
    out.mkdir()
    (out/"state_schema.json").write_bytes((temp/"cpu/state_schema.json").read_bytes())
    actual = hook.snapshot(after, cfg, out, 2)
    means = {k: float(x) if np.isfinite(x) else None for k, x in metrics.items()}
    expected = reference["checkpoints"][2]
    cpu.update(reference_sha256=sha(FAMILY/"readout-check/update.json"), after=actual,
               checkpoint_exact=actual == expected,
               metrics_exact=means == reference["completed_episode_means"], metrics=means)
    return dict(cpu=cpu, gpu=gpu, leaves_by_field=dict(groups), jax=jax.__version__,
                architecture=platform.machine(), cores=sorted(os.sched_getaffinity(0)),
                rms_norm=cfg["rms_norm"], recurrent_model=cfg["recurrent_model"],
                hook_sha256=sha(hook.__file__), trainer_sha256=reference["trainer_sha256"])


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        result = audit(Path(tmp))
    expected = read(OUTPUT/"result.json") if (OUTPUT/"result.json").exists() else None
    print(json.dumps(result["cpu"]["after"], indent=2))
    if expected is None:
        with (OUTPUT/"result.json").open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2, sort_keys=True)
            f.write("\n")
    else:
        assert result == expected, "The rerun differs from the archived recovery audit"
    assert result["cpu"]["checkpoint_exact"] and result["cpu"]["metrics_exact"]
