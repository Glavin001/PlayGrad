"""Fit tiny shared RGB students on disjoint demonstrations. Scoring uses the CPU ports."""

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from playgrad import visual_policy as visual
from playgrad.files import sha, write
from playgrad.visual_policy import AIM, BOOK, GALLERY, TASKS, THRUST

BATCH = 16
OPT = optax.adam(0.003)


def dataset(folder):
    with np.load(folder / "frames.npz", allow_pickle=False) as archive:
        frames = archive["rgb"]
    rows = [json.loads(s) for s in (folder / "labels.jsonl").read_text().splitlines()]
    if len(frames) != len(rows) or frames.dtype != np.uint8 or frames.shape[1:] != (96, 96, 3):
        raise ValueError("Invalid RGB dataset")
    seen = {}
    groups = {}
    for i, (frame, row) in enumerate(zip(frames, rows, strict=True)):
        task, split = row["task"], row["split"]
        if task not in TASKS or split not in ("train", "test", "adapt"):
            raise ValueError("Unknown task or split")
        digest = hashlib.sha256(frame).hexdigest()
        if row["index"] != i or row["rgb_sha256"] != digest:
            raise ValueError("Frame does not match its label")
        for key in (row["seed"], digest):
            if seen.setdefault((task, key), split) != split:
                raise ValueError("Repeated seed or image across splits")
        groups.setdefault((task, split), []).append(i)
    if len(groups) != 3 * len(TASKS):
        raise ValueError("Missing task split")
    return frames, rows, groups


def labels(task, rows):
    a = np.asarray([r["action"] for r in rows], dtype=np.float32)
    if task == BOOK:
        return a.astype(np.int32)
    if task == THRUST:
        return a[:, 4] * 2 - 1
    return a[:, :2] / 500


def initialize(seed):
    rng = np.random.default_rng(seed)

    def weights(n, m, gain):
        return rng.normal(0, gain / np.sqrt(n), (n, m)).astype(np.float32)

    return {
        "encoder": weights(visual.WIDTH, 64, 1.0),
        "bias": np.zeros(64, np.float32),
        "commands": weights(64, 7, 0.01),
        "offset": np.zeros(7, np.float32),
        "query": weights(64, 32, 1.0),
        "key": weights(64, 32, 1.0),
    }


def loss(p, batch, weight):
    x, t, tiles, index = batch
    y = visual.forward(p, x, jnp).reshape(3, BATCH, 7)
    scores = visual.forward(p, tiles, jnp)
    terms = jnp.stack(
        (
            jnp.square(y[0, :, 0] - t[0, :, 0]).mean(),
            jnp.square(y[1, :, 1:3] + 0.25 * y[1, :, 3:5] - t[1]).mean(),
            jnp.square(y[2, :, 1:3] + 0.25 * y[2, :, 5:7] - t[2]).mean(),
            optax.softmax_cross_entropy_with_integer_labels(scores, index).mean(),
        )
    )
    return (weight * terms).sum(), terms


@jax.jit
def update(p, opt, batch, weight):
    (_, terms), grads = jax.value_and_grad(loss, has_aux=True)(p, batch, weight)
    changes, opt = OPT.update(grads, opt, p)
    return optax.apply_updates(p, changes), opt, terms


def minibatch(rng, pools):
    x = np.zeros((3, BATCH, 1, visual.WIDTH), np.float32)
    t = np.zeros((3, BATCH, 2), np.float32)
    tiles = np.zeros((BATCH, 16, visual.WIDTH), np.float32)
    index = np.zeros(BATCH, np.int32)
    for i, task in enumerate(TASKS):
        if task not in pools:
            continue
        views, targets = pools[task]
        selected = rng.integers(len(views), size=BATCH)
        if task == BOOK:
            tiles, index = views[selected], targets[selected]
        else:
            x[i] = views[selected]
            if task == THRUST:
                t[i, :, 0] = targets[selected]
            else:
                t[i] = targets[selected]
    return x.reshape(3 * BATCH, 1, visual.WIDTH), t, tiles, index


def fit(start, params, pools, seed, steps, label, out, curve):
    # Each task contributes the same number of examples per batch. Give each
    # suite half the weight, with CE in units of uniform-book cross entropy.
    counts = np.array([int(k in pools) for k in TASKS], np.float32)
    weight = counts.copy()
    weight[0] *= max(1, counts[1:].sum())
    weight /= weight.sum()
    weight[3] /= np.log(15)
    opt = OPT.init(params)
    rng = np.random.default_rng(seed)
    history = []
    for i in range(1, steps + 1):
        params, opt, metrics = update(params, opt, minibatch(rng, pools), weight)
        history.append(metrics)
        if i == steps or i % max(1, steps // 10) == 0:
            losses = np.array(history).mean(0)
            if not np.isfinite(losses).all():
                raise FloatingPointError("Nonfinite visual loss")
            curve.append(
                {
                    "stage": label,
                    "updates": i,
                    "seconds": time.monotonic() - start,
                    "examples_drawn": i * BATCH * len(pools),
                    "mean_losses": {k: float(losses[TASKS.index(k)]) for k in pools},
                }
            )
            history = []
            write(out / "curve.json", curve)
    return jax.device_get(params)


def score(predict, task, rgb, rows, trials, stage):
    # The actor receives only pixels and the public action schema. State and
    # native rewards enter this evaluator after prediction.
    from playgrad import runtime

    success = []
    rewards = []
    errors = []
    for frame, row in zip(rgb, rows, strict=True):
        a = predict(task, frame)
        if task == THRUST:
            for s in runtime.thrust().episode(a[4], row["gap"]):
                pass
            ok = s["event"] == 1
            error = abs(a[4] - row["action"][4])
        else:
            s = runtime.reset(task, row["seed"])
            if task == BOOK:
                for command in [{"kind": "book_toggle"}, a, {"kind": "output"}]:
                    s = runtime.step(task, s, command)
                ok = s["completed"] > 0
                error = int(a["index"] != row["action"])
            else:
                s = runtime.step(task, s, a)
                ok = s["hits"] == 1
                error = float(np.linalg.norm(np.subtract(a[:2], row["action"][:2])) / 1000)
        success.append(int(ok))
        errors.append(error)
        rewards.append(float(s["score"]))
        trials.append(
            {
                "stage": stage,
                "seed": row["seed"],
                "task": task,
                "action": a,
                "success": bool(ok),
                "score": float(s["score"]),
                "action_error": float(error),
            }
        )
    return {
        "trials": len(rows),
        "successes": sum(success),
        "success_rate": float(np.mean(success)),
        "mean_score": float(np.mean(rewards)),
        "mean_action_error": float(np.mean(errors)),
    }


def run(folder, out, seed, steps):
    start = time.monotonic()
    frames, rows, groups = dataset(folder)
    initial = initialize(seed)
    curve = []
    trials = []

    def save(name, params):
        path = out / f"{name}.npz"
        np.savez(path, **params)
        return visual.load(path)

    def items(task, split):
        ids = groups[task, split]
        return frames[ids], [rows[i] for i in ids]

    def examples(task, split):
        rgb, records = items(task, split)
        views = np.concatenate(
            [visual.describe(rgb[i : i + 16], book=task == BOOK) for i in range(0, len(rgb), 16)]
        )
        return views, labels(task, records)

    def test(predict, tasks, stage):
        return {k: score(predict, k, *items(k, "test"), trials, stage) for k in tasks}

    # Hold out gallery pixels and demonstrations from pretraining. The separate
    # full student always starts from the original initialization.
    base = {k: examples(k, "train") for k in TASKS if k != GALLERY}
    frozen = fit(start, initial, base, seed, steps, "withheld", out, curve)
    withheld = save("withheld", frozen)
    pool = {GALLERY: examples(GALLERY, "adapt")}
    count = len(pool[GALLERY][0])
    adapt_steps = max(1, steps // 4)
    adaptation = {}
    for name, source in (("adapted", frozen), ("scratch", initial)):
        student = fit(start, source, pool, seed + 1, adapt_steps, name, out, curve)
        adaptation[name] = save(name, student)
    full = fit(
        start, initial, {**base, GALLERY: examples(GALLERY, "train")}, seed, steps, "joint", out, curve
    )
    joint = save("student", full)
    untrained = save("initial", initial)
    shutil.copyfile(visual.__file__, out / "visual_policy.py")
    if (folder / "manifest.json").is_file():
        shutil.copyfile(folder / "manifest.json", out / "dataset.json")
    trained_s = time.monotonic() - start
    print(f"Fitted RGB students in {trained_s:.2f}s. Scoring exported actors.", flush=True)
    transfer = {
        "withheld": test(withheld, [GALLERY], "withheld")[GALLERY],
        **{k: test(p, [GALLERY], k)[GALLERY] for k, p in adaptation.items()},
    }
    scores = {"initial": test(untrained, TASKS, "initial"), "joint": test(joint, TASKS, "joint")}
    with (out / "trials.jsonl").open("w") as f:
        for row in trials:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    probes = frames[groups[AIM, "test"]]
    for x in probes[:5]:
        joint(AIM, x)
    times = []
    for i in range(100):
        t = time.perf_counter_ns()
        joint(AIM, probes[i % len(probes)])
        times.append((time.perf_counter_ns() - t) / 1e6)
    report = {
        "seed": seed,
        "method": "RGB behavioral cloning on four decisions",
        "scope": "One visible-target shot, open-book selection with scripted open and take, or constant H4 thrust on generated gaps. CPU ports.",
        "pixels": "96x96 RGB. Full view or 16 compact public book tiles. RGB moments and luminance thumbnails, shared 64-unit tanh encoder.",
        "parameter_count": sum(p.size for p in full.values()),
        "updates_per_pretrain": steps,
        "batch_per_task": BATCH,
        "train_seconds": trained_s,
        "elapsed_seconds": time.monotonic() - start,
        "source_sha256": {f: sha(folder / f) for f in ("frames.npz", "labels.jsonl")},
        "counts": {k: {s: len(groups[k, s]) for s in ("train", "adapt", "test")} for k in TASKS},
        "latency_cpu_ms": {
            "scope": "batch one, RGB preprocessing and NumPy action on 3D aim, capture excluded",
            "median": float(np.median(times)),
            "p95": float(np.percentile(times, 95)),
        },
        "scores": scores,
        "holdout": {
            "task": GALLERY,
            "adapt_labels": count,
            "adapt_updates": adapt_steps,
            "scores": transfer,
        },
    }
    write(out / "evaluation.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
