"""Invariant observations and replay on pinned procedural development scenes."""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import jax
import numpy as np
import pytest

from playgrad import entity_epoch as epoch
from playgrad import entity_policy as policy
from playgrad import mixed, ppo
from playgrad.files import read, sha
from playgrad.procedural.partition import fingerprint, seed_for

RUN = Path("reports/entity-epoch")


def fixtures():
    return json.loads(gzip.decompress((RUN / "scenes.json.gz").read_bytes()))


def large():
    return next(r for r in fixtures() if r["size"] == "l" and r["split"] == "train")


def permuted(row):
    """Move body slots, remap device references and reverse each device list."""
    result = deepcopy(row)
    state = result["scene"]["env_state"]
    state["polygon"][4:] = reversed(state["polygon"][4:])
    for kind in ("circle", "joint", "thruster"):
        state[kind].reverse()
    bodies = state["polygon"] + state["circle"]
    slots = {b["id"]: i for i, b in enumerate(bodies)}
    for i, b in enumerate(bodies):
        b["id"] = i
    for j in state["joint"]:
        for axis in ("a_index", "b_index"):
            j[axis] = slots[j[axis]]
    for t in state["thruster"]:
        t["object_index"] = slots[t["object_index"]]
    return result


def test_slots_and_padding_never_reach_policy():
    row = large()
    moved = permuted(row)
    assert fingerprint(row["scene"]) == fingerprint(moved["scene"])
    a, b = map(epoch.Lane, (row, moved))
    assert a.observer.ids != b.observer.ids and set(a.observer.ids) == set(
        b.observer.ids
    )
    x = a.obs()
    np.testing.assert_array_equal(x, b.obs())
    for body in b.level.bodies:
        body["canonical_id"] = "other/" + str(body["id"])
    np.testing.assert_array_equal(policy.Observer(b.level)(b.state), x)
    b.level.bodies[0]["canonical_id"] = b.level.bodies[1]["canonical_id"]
    with pytest.raises(ValueError, match="canonical ID"):
        policy.Observer(b.level)
    actor = policy.load(RUN)
    y = x.copy()
    pad = ~y[:, :4].any(-1)
    assert pad.any()
    y[pad, 4:] = 10000
    np.random.default_rng(35).shuffle(y)
    np.testing.assert_allclose(
        policy.infer(actor, x), policy.infer(actor, y), atol=1e-6
    )
    np.testing.assert_allclose(
        policy.pool(actor["net"]["encoder"], x),
        policy.pool(actor["net"]["encoder"], y),
        atol=1e-6,
    )


def test_types_geometry_motion_and_connections():
    world = epoch.Lane(large())
    level = world.level
    values = world.obs()
    np.testing.assert_array_equal(
        values[:, :4].sum(0),
        [
            sum(b["active"] for b in level.scene["env_state"]["polygon"]),
            sum(b["active"] for b in level.scene["env_state"]["circle"]),
            2 * len(level.joints),
            len(level.thrusters),
        ],
    )
    polys, circles, joints, thrust = [values[values[:, k] == 1] for k in range(4)]
    bodies = np.r_[polys, circles][:, policy.A]
    np.testing.assert_array_equal(
        np.sort(bodies[:, 8:12].argmax(1)), sorted(b["role"] for b in level.active)
    )
    assert (
        polys[:, policy.A][:, 18:26].any() and (circles[:, policy.A][:, 27] > 0).all()
    )
    assert (joints[:, policy.B][:, 16:18].sum(1) == 1).all()
    for joint in level.joints:
        if joint["is_fixed_joint"]:
            continue
        pair = [level.bodies[joint[k + "_index"]]["position"] for k in ("a", "b")]
        assert any(
            np.allclose([r[policy.A][:2], r[policy.B][:2]], pair)
            and r[policy.EDGE][12 + joint["motor_binding"]] == 1
            and r[policy.DIRECTION] == 1
            for r in joints
        )
    for device in level.thrusters:
        assert any(
            r[policy.EDGE][3 + device["thruster_binding"]] == 1
            and np.allclose(
                r[policy.A][:2], level.bodies[device["object_index"]]["position"]
            )
            for r in thrust
        )
    state = deepcopy(world.state)
    state["v"][:3] = [1.5, -3.25, 2.0]
    changed = world.observer(state)
    assert not np.array_equal(values, changed)
    assert any(
        np.allclose(r[policy.A][2:4], [1.5, -3.25])
        and np.isclose(r[policy.A][7], np.tanh(0.2))
        for r in changed
    )


def test_action_masks_and_passive_scene():
    row = large()
    level = row["scene"]["env_state"]
    for j in level["joint"]:
        j["motor_auto"] = True
    for t in level["thruster"]:
        t["power"] = 0
    w = epoch.Lane(row)
    actor = policy.load(RUN)
    assert not w.mask.any() and not w.obs()[:, -6:].any()
    assert w.obs()[:, policy.AUTO].any()
    np.testing.assert_array_equal(policy.infer(actor, w.obs()), np.zeros(6))
    assert policy.action(actor, w.observer, w.state) == [0.0] * 6
    with np.load(RUN / "rollout.npz", allow_pickle=False) as z:
        mask = z["mask"]
        assert np.all(mask.any((0, 1))) and not z["native"][~mask].any()
        np.testing.assert_array_equal(z["obs"][..., -6:].max(-2) > 0, mask)
        gradient = jax.grad(lambda x: mixed.masked_logp(z["sample"], x, mask).sum())(
            z["mean"]
        )
        assert np.all(gradient[~mask] == 0) and np.any(gradient[mask] != 0)


def test_uniform_split_and_frozen_replay():
    report = read(RUN / "evaluation.json")
    assert read(RUN / "terminal.json")["status"] == "completed"
    rows = fixtures()
    seeds = {
        seed_for(size, split, epoch.INDEX + i)
        for size in "sml"
        for split, n in (("train", epoch.TRAIN), ("dev", epoch.DEV))
        for i in range(n)
    }
    assert {r["seed"] for r in rows} == seeds and len(seeds) == len(rows)
    assert len({fingerprint(r["scene"]) for r in rows}) == len(rows)
    assert all(fingerprint(r["scene"]) == r["canonical"] for r in rows)
    assert {r["seed"] for r in rows if r["split"] == "train"} == {
        r["seed"] for r in report["training_scenes"]
    }
    assert all(r["steps"] == 16 for r in report["training_scenes"])
    assert report["frozen_sha256"] == sha(RUN / "ckpt/actor_000008.npz")
    assert all(c["encoder_grad_norm"] > 0 for c in report["curve"])
    assert epoch.replay(RUN) == 12


def compare_checkpoint(actual, expected, *, cross_worker=False):
    """Require exact bytes except for explicitly bounded cross-worker float32 math."""
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    paths = jax.tree_util.tree_flatten_with_path(jax.device_get(actual))[0]
    leaves = jax.tree.leaves(jax.device_get(expected))
    peaks = {"params": 0.0, "mu": 0.0, "nu": 0.0}
    limits = {"params": 2.0**-23, "mu": 2.0**-25, "nu": 2.0**-32}
    for (path, x), y in zip(paths, leaves, strict=True):
        name = jax.tree_util.keystr(path)
        a, b = np.asarray(x), np.asarray(y)
        assert a.shape == b.shape and a.dtype == b.dtype, name
        assert np.isfinite(a).all() and np.isfinite(b).all(), name
        if a.tobytes() == b.tobytes():
            continue
        assert cross_worker and a.dtype == np.float32, name
        if name.startswith("['params']"):
            group = "params"
        else:
            assert name.startswith("['optimizer']"), name
            group = next((s for s in ("mu", "nu") if f".{s}[" in name), None)
            assert group, name
        gap = float(np.abs(a.astype(float) - b).max())
        assert gap <= limits[group], (name, gap)
        peaks[group] = max(peaks[group], gap)
    return peaks


def test_joint_encoder_optimizer_restore(tmp_path):
    # Cross-worker tolerance cannot excuse a changed checkpoint or rollout.
    for name, expected in read(RUN / "evaluation.json")["artifacts"].items():
        assert sha(RUN / name) == expected
    with np.load(RUN / "rollout.npz", allow_pickle=False) as z:
        batch = {k: z[k] for k in z.files}
    init = epoch.initialize()
    data, order = epoch.prepare(init, batch)
    uninterrupted = {**init, "order": order}
    template = jax.tree.map(np.zeros_like, uninterrupted)
    archived = ppo.restore(RUN / "ckpt/full_000004.npz", template, 4)
    final = ppo.restore(RUN / "ckpt/full_000008.npz", template, 8)
    compare_checkpoint(
        uninterrupted, ppo.restore(RUN / "ckpt/full_000000.npz", template, 0)
    )
    np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(480))
    (tmp_path / "ckpt").mkdir()
    for i, indices in enumerate(order):
        np.testing.assert_array_equal(
            np.bincount(batch["task"].ravel()[indices]), [20] * 3
        )
        if i == 4:
            path = ppo.save(uninterrupted, tmp_path, i)
            resumed = ppo.restore(path, template, i)
            compare_checkpoint(resumed, uninterrupted)
            print(
                "Archived midpoint maxima",
                compare_checkpoint(resumed, archived, cross_worker=True),
            )
        sub = jax.tree.map(lambda x, ix=indices: x[ix], data)
        uninterrupted, metrics = epoch.update(uninterrupted, sub)
        if i >= 4:
            # Read the saved schedule from the restored state, independently
            # of the uninterrupted branch's sampler cursor.
            ix = resumed["order"][int(resumed["cursor"])]
            resumed, restored_metrics = epoch.update(
                resumed, jax.tree.map(lambda x, j=ix: x[j], data)
            )
            compare_checkpoint((resumed, restored_metrics), (uninterrupted, metrics))
            archived, _ = epoch.update(archived, sub)
    print(
        "Archived full-run maxima",
        compare_checkpoint(uninterrupted, final, cross_worker=True),
    )
    print(
        "Archived suffix maxima", compare_checkpoint(archived, final, cross_worker=True)
    )
