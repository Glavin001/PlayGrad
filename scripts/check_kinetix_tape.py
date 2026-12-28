"""Exercise the recorded physics bridge against original Kinetix entity observations."""
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np

from playgrad.files import sha, write
from playgrad.kinetix_tape import concatenate, from_cpu, from_gpu
from playgrad.levels import Level
from playgrad.runtime import bindings

ROOT = Path("reports/kinetix-tape")
LEVELS = ["s/h4_thrust_aim", "s/h2_one_wheel_car", "m/arm_left", "m/h10_thrust_right_easy"]


def cases(level):
    inputs, outputs = [], []

    def capture(state, command, previous=None):
        nxt, tape = from_cpu(level, state, command, previous=previous)
        assert nxt == level.step(state, bindings(command))
        inputs.append(tape)
        outputs.append(nxt)
        return nxt, tape["active_pairs"][:, -1]

    # Two successive decisions for full entity continuity, then independent actions.
    nxt, prev = capture(level.reset(), [1.3, -.4, -1.1, 0., -.9, 2.])
    capture(nxt, [.5] * 6, prev)
    for action in range(11):
        capture(level.reset(), action)
    for action in [[0]*6, [1]*6, [2, 1, 2, 0, 0, 1], [1, 2, 0, 2, 1, 0]]:
        capture(level.reset(), dict(multi_discrete=action))
    deadline = dict(level.reset(), step=level.params["max_timesteps"] - 1)
    assert capture(deadline, 8)[0]["truncated"]
    # Move a scoring shape into slight overlap. All contacts come from mj_step.
    for role in (2, 3):
        target = next((b for b in level.active if b["role"] == role), None)
        if target is None:
            continue
        player = next(b for b in level.moving if b["role"] == 1)
        state = level.reset()
        i = level.slots[player["id"]] * 3
        state["q"][i:i+2] = [target["position"][0] + .01, target["position"][1]]
        nxt, _ = capture(state, 8)
        assert nxt["event"] == (1 if role == 2 else -1), (level.level_id, nxt)
    return concatenate(inputs), outputs


def gpu_layout(level, tape):
    """Re-encode genuine MuJoCo states in the decoded CUDA table layout, on CPU."""
    poses = tape["poses"][:, :, list(level.slots)]
    shape = (*poses.shape[:2], -1)
    model = level.model
    geoms = np.asarray(level.shape_ids)
    a, b = geoms[model.pair_geom1], geoms[model.pair_geom2]
    hits = tape["active_pairs"][..., a, b]
    pairs = np.broadcast_to(np.arange(model.npair), hits.shape)
    # Include a duplicate and a padded invalid slot. Only nonpositive distances count.
    pairs = np.concatenate([pairs, pairs[..., :1], -np.ones_like(pairs[..., :1])], -1)
    dist = np.where(np.concatenate([hits, hits[..., :1], hits[..., :1]], -1), 0., 1.)
    before = tape["before"][:, list(level.slots)]
    start = SimpleNamespace(q=before[..., :3].reshape(len(before), -1),
                            v=before[..., 3:].reshape(len(before), -1),
                            distance=tape["distance"], step=tape["step"])
    decoded = from_gpu(level, start, tape["action"], poses[..., :3].reshape(shape),
                       poses[..., 3:].reshape(shape), pairs, dist, previous=tape["previous"])
    for key in ("active_pairs", "poses", "before", "action", "distance", "step"):
        np.testing.assert_array_equal(tape[key], decoded[key])


def verify(level, tape, outputs, result):
    def compare(field, native):
        expected = [r[field] for r in outputs]
        np.testing.assert_allclose(native, expected, atol=2e-6, rtol=1e-6)

    for key in ("reward", "event", "terminated", "truncated"):
        compare(key, result[key])
    compare("step", result["steps"])
    compare("distance", result["last_distance"])
    np.testing.assert_array_equal(result["done"], result["terminated"] | result["truncated"])
    np.testing.assert_array_equal(result["success"], result["event"] == 1)
    commands = tape["action"]
    data = level.scene["env_state"]
    applied = [np.clip(commands[:, j["motor_binding"]], -1, 1) for j in data["joint"]]
    applied += [np.clip(commands[:, 4 + t["thruster_binding"]], 0, 1) for t in data["thruster"]]
    np.testing.assert_array_equal(result["applied"], np.column_stack(applied))
    assert result["action_match"].all()
    count = 0
    for k, values in result.items():
        if not k.startswith("obs_"):
            continue
        count += 1
        np.testing.assert_allclose(values[0], result["input_"+k][1], atol=1e-6, rtol=1e-6)
    assert count == 11
    split = level.fixed["num_polygons"]
    for prefix, poses, contacts in (("obs_", tape["poses"][:, -1], tape["active_pairs"][:, -1]),
                                   ("input_obs_", tape["before"], tape["previous"])):
        for kind, slots in (("polygon", slice(None, split)), ("circle", slice(split, None))):
            features = result[prefix + kind + "s"]
            p = poses[:, slots]
            np.testing.assert_allclose(features[..., :4], p[..., [0, 1, 3, 4]])
            np.testing.assert_allclose(features[..., 7], np.tanh(p[..., 5] / 10), atol=2e-6)
            np.testing.assert_allclose(features[..., 12], np.sin(p[..., 2]), atol=2e-6)
            np.testing.assert_allclose(features[..., 13], np.cos(p[..., 2]), atol=2e-6)
            np.testing.assert_array_equal(result[prefix + kind + "_mask"],
                np.tile([b["active"] for b in data[kind]], (len(outputs), 1)))
        physical = result[prefix+"attention_mask"][:, 3]
        np.testing.assert_array_equal(physical | physical.swapaxes(1, 2), contacts)
    kinds = set()
    for i, j in zip(*np.nonzero(np.triu(tape["active_pairs"].any((0, 1)))), strict=True):
        if level.bodies[i]["role"] * level.bodies[j]["role"] in (2, 3):
            kinds.add("circle_circle" if i >= split else "polygon_polygon" if j < split else "circle_polygon")
    return dict(decisions=len(outputs), entity_fields=count, scoring_pairs=sorted(kinds),
                hard_events=result["event"].astype(int).tolist(), timeouts=int(result["truncated"].sum()),
                max_reward_error=float(np.max(abs(result["reward"] - [s["reward"] for s in outputs]))),
                max_distance_error=float(np.max(abs(result["last_distance"] - [s["distance"] for s in outputs]))))


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    results = {}
    for name in LEVELS:
        level = Level(name)
        tape, outputs = cases(level)
        gpu_layout(level, tape)
        src, dst = (ROOT / (name.replace("/", "-") + suffix) for suffix in (".npz", "-native.npz"))
        np.savez_compressed(src, **tape)
        subprocess.run([".venv-kinetix/bin/python", "reference/kinetix_tape.py", src, dst], check=True,
                       env=dict(os.environ, PYTHONPATH="/work:/work/upstream/Kinetix"))
        with np.load(dst, allow_pickle=False) as data:
            results[name] = verify(level, tape, outputs, dict(data))
        print(name, results[name], flush=True)
    assert {pair for r in results.values() for pair in r["scoring_pairs"]} == {
        "polygon_polygon", "circle_polygon", "circle_circle"}
    write("reports/kinetix-tape.json",
          dict(backend="mujoco_cpu", cuda_executed=False, gpu_layout_round_trip=True, levels=results,
               level_sha256=sha("playgrad/levels.py"),
               oracle_sha256=sha("upstream/Kinetix/kinetix/environment/env.py")))


if __name__ == "__main__":
    main()
