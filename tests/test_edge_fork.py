"""State-only pilot. Check causality, detached targets and frozen replay evidence."""

import gzip
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad import edge_fork as f
from playgrad.files import read, sha

ROOT = Path("reports/edge-fork")


def test_loss_ordinary_and_stopped_difference():
    y = jnp.array([[[2.0], [1.0]]])
    pred = jnp.array([[[1.0], [3.0]]])
    assert f.loss(pred, y, 0.0) == pytest.approx(2.5)
    assert f.loss(pred, y, 0.5) == pytest.approx(7.0)
    np.testing.assert_array_equal(jax.grad(f.loss, 1)(pred, y, 0.5), 0.0)
    np.testing.assert_array_equal(jax.grad(f.loss, 0)(pred, y, 0.5), [[[-4.0], [5.0]]])
    assert f.loss(pred[:, ::-1], y[:, ::-1], 0.5) == f.loss(pred, y, 0.5)


def test_reject_collapsed_future_and_invalid_rank():
    a = np.arange(96, dtype=np.float32).reshape(8, 2, 6)
    assert f.spread(a, a)["min_ratio"] == 1.0
    for b in (np.zeros_like(a), a * 0.001, np.full_like(a, np.nan)):
        with pytest.raises(FloatingPointError):
            f.spread(a, b)
    events = np.array([[1, 1], [0, 0], [0, 1], [1, 0]])
    result = f.ranking(events, np.array([0, 0, 1, 1]))
    assert result["rankable"] == 2 and result["accuracy"] == 0.5 and result["crossings"] == 2
    with pytest.raises(ValueError):
        f.ranking(events[:2], np.array([1, 0]))


def test_matched_actions_and_snapshot_identity():
    paired = f.pairs(11487, 12)
    independent = f.pairs(11487, 12, unpaired=True)
    assert f.pairs(11487, 12) == paired
    for (a, b), (x, y) in zip(paired, independent, strict=True):
        assert a["parent"] == b["parent"] == x["parent"] != y["parent"]
        assert a["push"] == x["push"] != b["push"] == y["push"]
        assert a["parent"]["start"] == y["parent"]["start"]
        assert a["parent"]["friction"] == y["parent"]["friction"]
    first = paired[:1]
    before = f.digest(first)
    branch = f.collect(first)
    assert [branch[0][::-1]] == f.collect([first[0][::-1]])
    assert f.digest(first) == before


def test_frozen_event_replay_and_budget():
    terminal = read(ROOT / "terminal.json")
    report = read(ROOT / "evaluation.json")
    assert terminal["status"] == "completed" and terminal["elapsed_seconds"] < terminal["work_seconds"]
    for path, key in report["sources"].items():
        assert sha(path) == key
    for path, key in report["artifacts"].items():
        assert sha(ROOT / path) == key
    assert report["physical_steps"] == sum(report["step_counts"].values()) < 100000
    assert (
        report["step_counts"]["paired"]
        == report["step_counts"]["unpaired"]
        == f.TRAIN_PAIRS * 2 * f.HORIZON
    )
    archive = json.loads(gzip.decompress((ROOT / "cases.json.gz").read_bytes()))
    training, fitted = archive["paired"]
    independent, _ = archive["independent"]
    held, observed = archive["heldout"]
    assert training == f.pairs(f.TRAIN_SEED, f.TRAIN_PAIRS)
    assert independent == f.pairs(f.TRAIN_SEED, f.TRAIN_PAIRS, True)
    assert held == f.pairs(f.HELDOUT_SEED, f.TEST_PAIRS)
    train_pushes = {tuple(item["push"]) for pair in training for item in pair}
    held_pushes = {tuple(item["push"]) for pair in held for item in pair}
    assert len(held_pushes) == 2 * f.TEST_PAIRS and not train_pushes & held_pushes
    assert f.execute(training[0][0]) == fitted[0][0]
    assert f.execute(held[0][1]) == observed[0][1]
    x, y, events = f.tensors(held, observed)
    assert events.tolist() == report["native_events"]
    assert sum(r["crossed"] and r["drop"] is None for p in observed for r in p) == 6
    stronger = x[..., -2:].sum(axis=-1).argmax(axis=1)
    assert f.ranking(events, stronger) == report["controls"]["larger_impulse"]
    assert len(report["rows"]) == len(f.MODEL_SEEDS) * len(f.ARMS)
    with np.load(ROOT / "models.npz", allow_pickle=False) as assets:
        for row in report["rows"]:
            tag = f"{row['method']}_{row['seed']}"
            layers = tuple((assets[f"{tag}_w{i}"], assets[f"{tag}_b{i}"]) for i in range(3))
            pred = np.asarray(f.predict(layers, x))
            np.testing.assert_allclose(pred, assets[tag + "_prediction"], atol=1e-5)
            selected = f.decide(pred)
            assert selected.tolist() == row["choices"]
            assert row["native_replay_exact"]
            assert (
                sum(pair[k]["drop"] is not None for pair, k in zip(observed, selected, strict=True))
                == row["crossings"]
            )
            assert row["native"] == events[np.arange(len(events)), selected].tolist()
            assert row["embedding"]["min_ratio"] == pytest.approx(
                f.spread(y, pred)["min_ratio"], abs=1e-5
            )
            assert row["training_steps"] == report["step_counts"]["paired"]
            for key, value in f.ranking(events, selected).items():
                assert row[key] == value
