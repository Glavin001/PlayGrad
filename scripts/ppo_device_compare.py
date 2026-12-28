"""Verify a returned CUDA PPO task before comparing it with the original and CPU controller."""
import argparse
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write

REFERENCE = Path("reports/ppo-device.json")
CPU_TAPE = Path("reports/ppo-device-cpu.npz")


def trace(path, score):
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    expected = {"categories":(256, 20, 6), "q":(256, 20, 9), "v":(256, 20, 9), "value":(256, 20)}
    if set(arrays) != set(expected) or any(
        arrays[k].shape != shape or not np.isfinite(arrays[k]).all() for k, shape in expected.items()
    ):
        raise ValueError("Malformed or non-finite rollout")
    steps = np.asarray(score["lengths"])
    event = np.asarray(score["outcomes"])
    if (score["attempts"] != 20 or score["horizon"] != 256 or not score["completed"]
            or steps.shape != (20,) or event.shape != (20,)
            or np.any((steps < 1) | (steps > 256)) or not np.isin(event, [-1, 0, 1]).all()
            or np.any((event == 0) & (steps < 256))
            or score["wins"] != int((event == 1).sum()) or score["mean_length"] != steps.mean()):
        raise ValueError("Invalid episode boundary or result")
    live = np.arange(256)[:, None] < steps
    a = arrays["categories"]
    if (not np.issubdtype(a.dtype, np.integer) or np.any(a[~live] != -1) or
            np.any(a[live] < 0) or np.any(a[live] >= [3, 3, 3, 3, 2, 2])):
        raise ValueError("Invalid categories or terminal padding")
    return arrays, live


def verified_files(task):
    receipt = read(task.parent/"receipt.json")
    if receipt["status"] != "completed" or receipt["protocol_violation"] or receipt["returncode"] != 0:
        raise ValueError("Incomplete or out-of-protocol receipt")
    hashes = {f:sha(task/f) for f in ("score.json", "rollout.npz")}
    if any(v != receipt["hashes"].get(f"task/{k}") for k,v in hashes.items()):
        raise ValueError("Unverified device artifact")
    return hashes


def compare(task, cpu=Path("runs/ppo-device/cpu")):
    hashes = verified_files(task)
    record, gpu = read(REFERENCE), read(task/"score.json")
    host, source = record["playgrad"], record["original"]
    if gpu["backend"] != "nabla_cuda" or host["backend"] != "mujoco_cpu":
        raise ValueError("Unexpected backend")
    if any(gpu[k] != host[k] for k in ("package", "policy", "actions_verified_at_reset")):
        raise ValueError("Policy identity mismatch")
    baseline, valid = trace(CPU_TAPE, host)
    if cpu.exists():
        if read(cpu/"score.json") != host:
            raise ValueError("Local CPU result does not match the committed reference")
        other, _ = trace(cpu/"rollout.npz", host)
        for k in baseline:
            np.testing.assert_array_equal(other[k], baseline[k])
    if (record["matching_wins"] != 20 or record["matching_lengths"] != 20 or
            record["matching_actions"] != valid.sum() or source["lengths"] != host["lengths"]):
        raise ValueError("The CPU tape is not an exact proxy for the original actions and lengths")
    candidate, device_live = trace(task/"rollout.npz", gpu)
    joint = valid & device_live
    same = np.all(candidate["categories"] == baseline["categories"], axis=-1)
    diff = joint & ~same
    first = [int(np.flatnonzero(row)[0]+1) if row.any() else None for row in diff.T]
    values = {}
    for k in ("q", "v", "value"):
        err = abs(candidate[k][joint]-baseline[k][joint])
        values[k] = dict(max_abs=float(err.max()), p95_abs=float(np.percentile(err, 95)))
    return dict(level=host["policy"]["level"], package=gpu["package"], gpu_hashes=hashes,
                reference_trace=sha(CPU_TAPE), attempts=20, run=task.parent.name,
                original_wins=source["wins"], cpu_wins=host["wins"], gpu_wins=gpu["wins"],
                original_mean_length=source["mean_length"], gpu_mean_length=gpu["mean_length"],
                matching_success=int(((np.array(gpu["outcomes"]) == 1) == source["success"]).sum()),
                matching_cpu_events=int((np.array(gpu["outcomes"]) == host["outcomes"]).sum()),
                matching_lengths=int((np.array(gpu["lengths"]) == source["lengths"]).sum()),
                shared_decisions=int(joint.sum()), matching_actions=int((joint & same).sum()),
                first_action_mismatch=first, cpu_state_and_value_error=values,
                note="Positions, velocities and value outputs compare with CPU. Original actions and lengths match CPU.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", type=Path, default=Path("runs/ppo-device/cpu"))
    args = parser.parse_args()
    result = compare(args.task, args.cpu)
    write(args.out, result)
    print(result)
