"""Run the small CPU edge intervention experiment under the local supervisor."""

import argparse
import gzip
import json
import sys
from pathlib import Path

from playgrad import supervisor
from playgrad.files import sha, write


def evaluate(out):
    import jax
    import numpy as np

    from playgrad import edge_fork as f

    if jax.default_backend() != "cpu":
        raise ValueError("CPU diagnostic only")
    paired = f.pairs(f.TRAIN_SEED, f.TRAIN_PAIRS)
    independent = f.pairs(f.TRAIN_SEED, f.TRAIN_PAIRS, unpaired=True)
    held = f.pairs(f.HELDOUT_SEED, f.TEST_PAIRS)

    def parents(rows):
        return {f.digest(item["parent"]) for pair in rows for item in pair}

    if (
        len(parents(paired)) != f.TRAIN_PAIRS
        or len(parents(independent)) != 2 * f.TRAIN_PAIRS
        or len(parents(held)) != f.TEST_PAIRS
        or parents(held) & parents(independent)
        or not parents(paired) <= parents(independent)
    ):
        raise ValueError("Unexpected snapshot overlap")
    calls = {}

    def collect(name, rows):
        data = f.collect(rows)
        calls[name] = sum(r["ticks"] for pair in data for r in pair)
        return data

    left = collect("paired", paired)
    right = collect("unpaired", independent)
    train = {"paired": f.tensors(paired, left), "unpaired": f.tensors(independent, right)}
    np.testing.assert_array_equal(train["paired"][0][..., -2:], train["unpaired"][0][..., -2:])
    models = {}
    for seed in f.MODEL_SEEDS:
        start = f.init(seed)
        for arm, coefficient in f.ARMS.items():
            source = "unpaired" if arm.startswith("unpaired") else "paired"
            x, y, _ = train[source]
            params, curve = f.fit(start, x, y, coefficient)
            curve = np.asarray(curve)
            if not np.isfinite(curve).all():
                raise FloatingPointError("Invalid training loss")
            models[(seed, arm)] = (
                params,
                {
                    "train": source,
                    "seed": seed,
                    "method": arm,
                    "weight": coefficient,
                    "first_loss": float(curve[0]),
                    "last_loss": float(curve[-1]),
                    "training_steps": calls[source],
                },
            )
    # Every model is frozen before the common held-out interventions are simulated.
    future = collect("heldout", held)
    test, observed, events = f.tensors(held, future)
    checks = collect("reverse_order_replays", [p[::-1] for p in held[: len(f.SCENARIOS)]])
    if checks != [p[::-1] for p in future[: len(checks)]]:
        raise ValueError("Branch restoration failed")
    archive = {"paired": (paired, left), "independent": (independent, right), "heldout": (held, future)}
    (out / "cases.json.gz").write_bytes(
        gzip.compress(json.dumps(archive, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
    )
    evaluated = []
    assets = {}
    for (seed, arm), (params, row) in models.items():
        prefix = f"{arm}_{seed}"
        for i, (w, b) in enumerate(params):
            assets[f"{prefix}_w{i}"] = np.asarray(w)
            assets[f"{prefix}_b{i}"] = np.asarray(b)
        predicted = np.asarray(f.predict(params, test))
        assets[f"{prefix}_prediction"] = predicted
        choice = f.decide(predicted)
        # Execute the frozen choice as an actual one-block policy. The other
        # branch's outcome never enters the model or the action selection.
        selected = collect(prefix, [[p[c]] for p, c in zip(held, choice, strict=True)])
        if any(r[0] != pair[c] for r, pair, c in zip(selected, future, choice, strict=True)):
            raise ValueError("Downstream replay differs from measured branch")
        row.update(
            f.ranking(events, choice),
            embedding=f.spread(observed, predicted),
            native_replay_exact=True,
            choices=choice.tolist(),
            native=[r[0]["crossed"] for r in selected],
        )
        evaluated.append(row)
    np.savez_compressed(out / "models.npz", **assets)
    if sum(calls.values()) >= 100000:
        raise ValueError("Diagnostic budget exceeded")
    aggregate = {
        arm: {
            k: float(np.mean([row[k] for row in evaluated if row["method"] == arm]))
            for k in ("accuracy", "rate", "crossings")
        }
        for arm in f.ARMS
    }
    summary = {
        "scope": "exploratory CPU state-only prediction diagnostic, excluded from H5 and optimizer comparisons",
        "parent_seed": f.TRAIN_SEED,
        "heldout_seed": f.HELDOUT_SEED,
        "model_seeds": f.MODEL_SEEDS,
        "updates": f.UPDATES,
        "width": f.WIDTH,
        "rate": f.RATE,
        "latent": f.LATENT,
        "paired_parents": f.TRAIN_PAIRS,
        "unpaired_parents": 2 * f.TRAIN_PAIRS,
        "heldout_parents": f.TEST_PAIRS,
        "train_snapshot_overlap_with_heldout": 0,
        "shared_interventions": True,
        "step_counts": calls,
        "physical_steps": sum(calls.values()),
        "rows": evaluated,
        "means": aggregate,
        "native_events": events.tolist(),
        "controls": {
            "expected_random_rate": float(events.mean()),
            "oracle_rate": float(events.max(axis=1).mean()),
            "larger_impulse": f.ranking(events, test[..., -2:].sum(axis=-1).argmax(axis=1)),
        },
        "artifacts": {p.name: sha(p) for p in (out / "models.npz", out / "cases.json.gz")},
        "sources": {
            p: sha(p)
            for p in (
                "playgrad/edge_fork.py",
                "scripts/edge_fork.py",
                "playgrad/edge.py",
                "playgrad/levels.py",
                "playgrad/overlaps.py",
            )
        },
    }
    write(out / "evaluation.json", summary)
    print(summary["physical_steps"], "steps", aggregate, summary["controls"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        evaluate(args.out)
    else:
        supervisor.run([sys.executable, __file__, "--out", str(args.out), "--worker"], args.out, 240)
