"""Independent checks of the frozen training tape verifier."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from nablapo.core import critic

from scripts.h4_critic_wiring import fit, mask_checks, pooled, td


def test_pinned_pre_fit_and_timeout():
    # Probe make_fit without changing parameters. Isolate the choice of input and
    # targets even when reset observations and rewards are far apart.
    cfg = SimpleNamespace(
        state="pre",
        norm_eps=1e-8,
        epochs_late=(),
        skip_loss=0,
        epochs=1,
        minibatches=1,
        lam=0.95,
    )
    opt = optax.set_to_zero()

    def apply(params, x):
        return x[:, 0] * params

    fit_fn = critic.make_fit(cfg, 0.99, apply, opt)
    pre = np.array(
        [[[1.0, 3.0], [3.0, 1.0]], [[0.0, 1.0], [2.0, 0.0]], [[0.0, 2.0], [1.0, 2.0]]],
        np.float32,
    )
    post = pre + 5.0
    norm = (np.array([0.5, 0.25]), np.array([0.125, 0.5]), np.array(14.0))
    r = np.array([[0.0, 0.1], [1.0, 0.0], [10.0, 10.0]], np.float32)
    term = np.array([[0, 0], [1, 0], [0, 0]], bool)
    done = np.array([[0, 0], [1, 1], [0, 0]], bool)
    v2 = np.ones_like(r) * 0.25
    obs = {"cobs": post, "cobs_pre": pre, "r": r, "term": term, "done": done, "v2": v2}
    key = jax.random.PRNGKey(234)
    _, _, _, target, quality = fit_fn(
        jnp.float32(1.0),
        opt.init(jnp.float32(1.0)),
        norm,
        jax.tree.map(jnp.asarray, obs),
        key,
    )
    y = td(*(x[None] for x in (r, term, done, v2)))[0]
    np.testing.assert_allclose(y, target, atol=2e-6)
    np.testing.assert_allclose(y[1], [1.0, 0.99 * 0.25])
    np.testing.assert_allclose(y[-1], 10.0 + 0.99 * 0.25)
    pred = np.clip((pre - norm[0]) / np.sqrt(norm[1] + 1e-8), -10, 10)[..., 0]
    mse, ev = fit(pred, y)
    np.testing.assert_allclose(quality, [mse, mse, ev, ev], atol=1e-5)
    norm4 = (np.tile(norm[0], 2), np.tile(norm[1], 2), norm[2])
    rows = np.tile(pre, (1, 1, 2)).reshape(-1, 4)
    for a, b in zip(
        pooled(norm4, rows), critic.update_norm(norm4, rows, 0.01, "count"), strict=True
    ):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_masks_reject_false_end_and_cross_reset_leak():
    age = np.arange(257).reshape(-1, 1, 1) % 256
    event = np.zeros_like(age)
    event[-1] = -1
    r = event.astype(np.float32)
    x = np.zeros((257, 1, 1, 4), np.float32)
    tape = {
        "term_event": event,
        "term_age": age,
        "r": r,
        "term_native": r,
        "term": event != 0,
        "done": (event != 0) | (age == 255),
        "index": np.zeros_like(age),
        "cobs_pre": x,
        "cobs": x,
        "hist": x,
    }
    resets = np.zeros((1, 4))
    checks = mask_checks(tape, resets)
    assert checks["timeouts"] == checks["hazards"] == 1
    with pytest.raises(AssertionError):
        mask_checks(dict(tape, done=event != 0), resets)
    drift = x.copy()
    drift[-1, ..., 2] = 1.0
    with pytest.raises(AssertionError):
        mask_checks(dict(tape, cobs_pre=drift, hist=drift), resets)


def test_archive_masks_normalization_and_next_values():
    from pathlib import Path

    from playgrad.files import read, sha
    from reference.h4_critic import weights
    from scripts.h4_critic_eval import numpy_net
    from scripts.h4_critic_wiring import errors, initial, reset_inputs

    report = read("reports/critic-evaluation/wiring.json")
    run = Path(report["run"])
    assert all(sha(run / name) == digest for name, digest in report["source"].items())
    with np.load(run / "windows.npz", allow_pickle=False) as tape:
        a = dict(tape)
    assert len(report["rows"]) == report["updates"] == len(a["v2"]) == 256
    assert report["masks"] == mask_checks(a, reset_inputs())
    assert report["td"]["max_abs"] < 1e-6
    assert report["normalizer_max_error"] < 2e-6
    assert report["replay"]["max_weight_error"] < 1e-5
    assert report["replay"]["weight_rmse"] < 1.0e-3 * report["replay"]["update_rmse"]
    old = initial(read(run / "config.json")["values"])
    for i in (0, 127, 139, 159, 255):
        if i:
            last = weights(run, i)
            old = last["critic"], last["cnorm"]
        prev, norm = old
        row = report["rows"][i]
        assert row["snapshot"] == sha(run / f"ckpt/full_{i + 1:06d}.npz")
        pred = numpy_net(a["cobs"][i], prev, norm)
        np.testing.assert_allclose(
            errors(pred, a["v2"][i])["rmse"], row["v2"]["rmse"], atol=1e-9, rtol=0
        )
        _, _, count = pooled(norm, a["cobs_pre"][i])
        assert row["norm_count"] == count
    assert report["v2"]["next_previous_snapshot"]["rmse"] < 3.0e-5
    for wrong in (
        "pre_previous_snapshot",
        "next_updated_norm",
        "next_updated_snapshot",
    ):
        assert report["v2"][wrong]["rmse"] > 1.0e-2


def test_matched_reset_contrasts():
    from pathlib import Path

    from playgrad.files import read
    from scripts.h4_critic_compare import compare

    folder = Path("reports/critic-evaluation")
    report = compare(folder)
    assert report == read(folder / "paired.json")
    for row in report["pairs"]:
        first, second = [
            read(folder / f"replay-{row[k]}" / "evaluation.json")["groups"]["0"][
                "finite"
            ]
            for k in ("before", "after")
        ]
        for field, key in (
            ("prediction", "predicted"),
            ("return", "observed"),
            ("absolute_error", "mae"),
            ("bias", "bias"),
        ):
            assert row["changes"][field]["mean"] == pytest.approx(
                second[key] - first[key], abs=1e-10
            )
