"""Check the fixed one-epoch training trace without drawing new layouts."""

import gzip
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from playgrad import mixed, ppo
from playgrad.files import read, sha
from playgrad.procedural.partition import fingerprint, seed_for

RUN = Path("reports/mixed-epoch")


def unpack(name):
    with np.load(RUN / f"{name}.npz", allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def generated():
    return json.loads(gzip.decompress((RUN / "scenes.json.gz").read_bytes()))


def test_disjoint_scenes_and_artifacts():
    terminal = read(RUN / "terminal.json")
    assert (
        terminal["status"] == "completed"
        and terminal["elapsed_seconds"] < terminal["work_seconds"] <= 540
    )
    meta = read(RUN / "evaluation.json")
    for name, digest in meta["artifacts"].items():
        assert sha(RUN / name) == digest
    assert meta["decisions"] == 2048
    assert len(meta["worlds"]) == 32
    assert meta["development"]["0"]["seeds"] == meta["development"]["8"]["seeds"]
    assert meta["development"]["8"]["max_action_error"] <= 1e-4
    rows = generated()
    assert len(rows) == 24 and len({row["canonical"] for row in rows}) == 24
    for i, row in enumerate(rows):
        split = "train" if i < 16 else "dev"
        assert row["split"] == split
        assert row["seed"] == seed_for("s", split, meta["index"] + i % 16)
        assert fingerprint(row["scene"]) == row["canonical"]


def test_replay_each_lane_with_saved_samples():
    batch = unpack("rollout")
    lanes = mixed.worlds(generated(), "train")
    assert len(lanes) == 32
    for i, lane in enumerate(lanes):
        np.testing.assert_array_equal(lane.mask, batch["mask"][0, i])
        for t in range(64):
            assert lane.steps == batch["age"][t, i]
            np.testing.assert_allclose(lane.obs(), batch["obs"][t, i], atol=1e-5)
            nxt, reward, event, term, trunc, native, contacts = lane.advance(
                batch["sample"][t, i]
            )
            np.testing.assert_allclose(nxt, batch["next_obs"][t, i], atol=1e-5)
            np.testing.assert_array_equal(native, batch["native"][t, i])
            assert abs(reward - batch["reward"][t, i]) < 1e-5
            assert event == batch["event"][t, i]
            assert term == batch["terminated"][t, i]
            assert trunc == batch["truncated"][t, i]
            assert not (term and trunc)
            assert contacts == batch["contacts"][t, i]


def test_masked_gaussian_and_truncation():
    a = jnp.array([0.4, 0.2, 0.1, 1.0, -0.9, 0.7])
    mask = jnp.array([True, False, False, False, False, True])
    grad = jax.grad(lambda x: mixed.masked_logp(a, x, mask))(jnp.zeros_like(a))
    np.testing.assert_array_equal(grad != 0, mask)
    zeros = jnp.zeros((3, 1))
    ends = jnp.array([[True], [False], [False]])
    timeouts = jnp.array([[False], [True], [False]])
    advantage, _ = ppo.gae(
        zeros.at[2].set(10.0), zeros, jnp.ones_like(zeros), ends, timeouts, 0.9, 1.0
    )
    np.testing.assert_allclose(advantage[:, 0], [0.0, 0.9, 10.9])


def test_restored_suffix_and_permutation():
    rows = unpack("rollout")
    data = jax.device_put(unpack("minibatches"))
    template = {**mixed.initialize(0), "order": jnp.zeros((8, 256), jnp.int32)}
    run = ppo.restore(RUN / "ckpt/full_000004.npz", template, 4)
    expected = ppo.restore(RUN / "ckpt/full_000008.npz", template, 8)
    order = np.asarray(run["order"])
    np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(2048))
    for indices in order:
        np.testing.assert_array_equal(
            np.bincount(rows["task"].ravel()[indices]), [128, 64, 64]
        )
    for indices in order[4:]:
        run, _ = mixed.update(run, jax.tree.map(lambda a, idx=indices: a[idx], data))
    assert mixed.identical(run, expected)
    x = data["obs"][:32]

    def predict(x):
        return mixed.predict(run["params"], run["norm"], x)[0]

    actions = predict(x)
    np.testing.assert_allclose(predict(x[::-1]), actions[::-1], atol=1e-6)
    np.testing.assert_allclose(predict(x[:1]), actions[:1], atol=1e-6)
