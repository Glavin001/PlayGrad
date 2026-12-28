"""Small state-only alternative-future prediction diagnostic on the ball-edge demo."""

import json
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import optax

from playgrad.edge import (
    FRICTIONS,
    HORIZON,
    LEDGE,
    PROBE,
    PULSE,
    RADIUS,
    STARTS,
    TOP,
    Edge,
)
from playgrad.procedural.partition import digest

# One dataset, two paired initializations. This pilot has no confirmatory seed reuse.
TRAIN_SEED = 215491
HELDOUT_SEED = 818145
MODEL_SEEDS = (37061, 57251)
TRAIN_PAIRS = 96
TEST_PAIRS = 72
SCENARIOS = tuple((s, f) for s in STARTS for f in FRICTIONS)
UPDATES = 160
WIDTH = 48
RATE = 0.003
ARMS = {"paired_delta": 0.5, "paired_ordinary": 0.0, "unpaired_ordinary": 0.0}
LATENT = ("ball_x24", "ball_x54", "ball_x90", "ball_y90", "pusher_x24", "pusher_x90")


@cache
def game(start, friction):
    return Edge(start, friction)


def snapshot(start, friction, rng):
    """Vary launch position and gap without moving the ledge or touching the blocker."""
    state = game(start, friction).reset()
    x = float(rng.uniform(1.93, 2.43))
    gap = float(rng.uniform(0.015, 0.18))
    state["q"][3] = x
    state["q"][0] = x - 0.36 - RADIUS - gap
    if start == "rolling":
        speed = float(rng.uniform(0.75, 1.7))
        state["v"][3] = speed
        state["v"][5] = -speed / RADIUS
    state["distance"] = LEDGE - x
    return {"start": start, "friction": friction, "snapshot": state}


def pairs(seed, n, unpaired=False):
    """Match exact interventions, initial strata and first parents across arms."""
    if n % len(SCENARIOS):
        raise ValueError("Expected complete scenario strata")
    controls, primary, extra = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    rows = []
    for i in range(n):
        start, friction = SCENARIOS[i % len(SCENARIOS)]
        first = snapshot(start, friction, primary)
        second = snapshot(start, friction, extra) if unpaired else first
        # Two independently sampled half-pulse amplitudes. Randomize arm order.
        pushes = [controls.uniform(0.45, 1.0, 2), controls.uniform(-1.0, 0.65, 2)]
        if controls.random() < 0.5:
            pushes.reverse()
        rows.append(
            [{"parent": s, "push": p.tolist()} for s, p in zip((first, second), pushes, strict=True)]
        )
    return rows


def features(row):
    """No future observations, contact data, branch labels, seed or row index."""
    p = row["parent"]
    state = p["snapshot"]
    return np.array(
        [
            state["q"][0] - 1.5,
            state["q"][3] - 2.0,
            state["v"][3] / 1.7,
            FRICTIONS[p["friction"]] / 0.38,
            float(p["start"] == "blocked"),
            *row["push"],
        ],
        np.float32,
    )


def execute(row):
    """Restore the complete parent for every branch and step the real CPU port."""
    p = row["parent"]
    level = game(p["start"], p["friction"])
    state = json.loads(json.dumps(p["snapshot"], allow_nan=False))
    if state["step"] or state["truncated"] or state["terminated"]:
        raise ValueError("Expected an untouched starting snapshot")
    pushes = np.asarray(row["push"])
    if pushes.shape != (2,) or not np.isfinite(pushes).all() or np.any(abs(pushes) > 1):
        raise ValueError("Expected two normalized pulse amplitudes")
    poses = []
    for i in range(HORIZON):
        state = level.step(state, float(pushes[2 * i // PULSE]) if i < PULSE else 0.0)
        if i + 1 in (PROBE, 54, HORIZON):
            poses.append(state["q"])
    if state["step"] != HORIZON or not state["truncated"]:
        raise ValueError("Incomplete simulation call accounting")
    # Frozen state encoder in physical coordinates at three times. None of the
    # discrete event fields or the reward is part of the regression targets.
    q = np.asarray(poses)
    embedding = np.r_[
        (q[:, 3] - LEDGE) / 1.5, (q[-1, 4] - TOP - RADIUS) / 5.0, (q[[0, 2], 0] - LEDGE) / 2.0
    ]
    if not np.isfinite(embedding).all():
        raise FloatingPointError("Non-finite future observation")
    return {
        "embedding": embedding.tolist(),
        "crossed": int(state["score"]),
        "crossing": state["crossed_at"],
        "drop": state["dropped_at"],
        "ticks": state["step"],
    }


def collect(rows):
    before = digest(rows)
    futures = [[execute(row) for row in pair] for pair in rows]
    if digest(rows) != before:
        raise ValueError("Mutated parent snapshot")
    return futures


def tensors(rows, futures):
    x = np.array([[features(row) for row in pair] for pair in rows])
    y = np.array([[r["embedding"] for r in pair] for pair in futures], np.float32)
    event = np.array([[r["crossed"] for r in pair] for pair in futures])
    return x, y, event


def init(seed):
    rng = np.random.default_rng(seed)
    layers = []
    for a, b in [(7, WIDTH), (WIDTH, WIDTH), (WIDTH, len(LATENT))]:
        layers.append(
            (jnp.asarray(rng.normal(0.0, np.sqrt(2 / (a + b)), (a, b)), jnp.float32), jnp.zeros(b))
        )
    return tuple(layers)


def predict(params, x):
    for w, b in params[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def loss(pred, target, coefficient):
    target = jax.lax.stop_gradient(target)
    residual = pred - target
    ordinary = jnp.mean(residual**2)
    delta = jnp.mean((residual[:, 1] - residual[:, 0]) ** 2)
    return ordinary + coefficient * delta


@jax.jit
def fit(params, x, y, weight):
    """Identical full-batch schedule across arms, independent of evaluation."""
    optimizer = optax.adam(RATE)

    def step(carry, _):
        params, opt_state = carry
        value, grad = jax.value_and_grad(lambda p: loss(predict(p, x), y, weight))(params)
        update, opt_state = optimizer.update(grad, opt_state, params)
        return (optax.apply_updates(params, update), opt_state), value

    (trained, _), curve = jax.lax.scan(step, (params, optimizer.init(params)), None, length=UPDATES)
    return trained, curve


def decide(prediction):
    # Larger predicted ball excursion towards the native crossing plane wins.
    # Resolve exact ties by the first candidate after randomized presentation.
    return np.asarray(prediction)[..., :3].max(axis=-1).argmax(axis=1)


def ranking(events, choices):
    ids = np.arange(len(events))
    achieved = events[ids, choices]
    distinct = events[:, 0] != events[:, 1]
    if not distinct.any():
        raise ValueError("No true action-dependent outcome in this split")
    return {
        "correct": int(achieved[distinct].sum()),
        "rankable": int(distinct.sum()),
        "ties": int((~distinct).sum()),
        "accuracy": float(achieved[distinct].mean()),
        "crossings": int(achieved.sum()),
        "episodes": len(achieved),
        "rate": float(achieved.mean()),
    }


def spread(targets, pred):
    y, p = (value.reshape(-1, value.shape[-1]) for value in (targets, pred))
    vt, vp = y.var(0), p.var(0)
    if not (
        np.isfinite(vp).all()
        and np.isfinite(vt).all()
        and np.all(vt > 1e-6)
        and np.all(vp > 1e-6)
        and np.all(vp / vt > 0.01)
    ):
        raise FloatingPointError("Collapsed or invalid held-out embedding")
    return {
        "target_variance": vt.tolist(),
        "prediction_variance": vp.tolist(),
        "min_ratio": float((vp / vt).min()),
        "mse": float(np.mean((pred - targets) ** 2)),
        "difference_mse": float(np.mean(np.diff(pred - targets, axis=1) ** 2)),
    }
