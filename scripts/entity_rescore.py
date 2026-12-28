"""Verify the original rollout and rescore frozen actors after overlap scoring changes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from playgrad import entity_epoch as epoch
from playgrad import entity_policy as policy
from playgrad.files import read, sha, write

MODES = ("idle", "initial", "trained")


def training_check(run, rows):
    checked = []
    actor = policy.load(run, 0)
    with np.load(run / "rollout.npz", allow_pickle=False) as z:
        saved = {k: z[k] for k in z.files}
    lanes = [epoch.Lane(row) for row in rows if row["split"] == "train"]
    horizon, n = saved["reward"].shape
    if len(lanes) != n:
        raise ValueError("training lane count mismatch")
    for i, lane in enumerate(lanes):
        checked.append(
            {"seed": lane.seed, "additional_score_pairs": list(lane.level.score_pairs)}
        )
    max_mean_error = 0.0
    for t in range(horizon):
        obs = np.stack([lane.obs() for lane in lanes])
        mean = np.asarray(policy.infer(actor, obs))
        max_mean_error = max(
            max_mean_error, float(np.abs(mean - saved["mean"][t]).max())
        )
        for i, lane in enumerate(lanes):
            age = lane.steps
            nxt, reward, event, term, trunc, action, contacts = lane.advance(
                saved["sample"][t, i]
            )
            fields = {
                "obs": obs[i],
                "next_obs": nxt,
                "reward": np.float32(reward),
                "event": event,
                "terminated": term,
                "truncated": trunc,
                "native": action,
                "contacts": contacts,
                "age": age,
                "task": lane.task,
                "mask": lane.mask,
            }
            for key, value in fields.items():
                if not np.array_equal(saved[key][t, i], value):
                    raise ValueError(f"training difference: {lane.seed} step {t} {key}")
    if max_mean_error > 1e-6:
        raise ValueError("initial actor output changed")
    return {
        "decisions": horizon * n,
        "scenes": checked,
        "exact_fields": sorted(fields),
        "initial_mean_error": max_mean_error,
    }


def compare(current, native):
    metrics = {}
    for mode in MODES:
        rows = []
        for after, paired in zip(current["episodes"], native["episodes"], strict=True):
            if after["seed"] != paired["seed"]:
                raise ValueError("inconsistent development seeds")
            before = paired[mode]["cpu"]
            original = paired[mode]["original"]
            changed = after[mode] != before
            rows.append(
                {
                    "seed": after["seed"],
                    "changed": changed,
                    "before_event": before["event"],
                    "after_event": after[mode]["event"],
                    "original_event": original["event"],
                    "original_steps": original["steps"],
                    "after_steps": after[mode]["steps"],
                }
            )
        metrics[mode] = {
            "matching_events_before": sum(
                r["before_event"] == r["original_event"] for r in rows
            ),
            "matching_events_after": sum(
                r["after_event"] == r["original_event"] for r in rows
            ),
            "matching_event_and_step_after": sum(
                r["after_event"] == r["original_event"]
                and r["after_steps"] == r["original_steps"]
                for r in rows
            ),
            "differences": [
                r
                for r in rows
                if r["changed"] or r["after_event"] != r["original_event"]
            ],
        }
    return metrics


def rescore(run):
    report = read(run / "evaluation.json")
    native = read(run / "original.json")
    if native["training_sha256"] != sha(run / "evaluation.json"):
        raise ValueError("mismatched native evaluation")
    for relative, expected in report["artifacts"].items():
        if sha(run / relative) != expected:
            raise ValueError("artifact changed " + relative)
    rows = json.loads(gzip.decompress((run / "scenes.json.gz").read_bytes()))
    training = training_check(run, rows)
    development = epoch.evaluate(run, rows)
    metrics = compare(development, native)
    return {
        "training_sha256": native["training_sha256"],
        "frozen_sha256": report["frozen_sha256"],
        "original_sha256": sha(run / "original.json"),
        "training": training,
        "development": development,
        "agreement": metrics,
        "sources": {
            p: sha(p)
            for p in (
                "scripts/entity_rescore.py",
                "playgrad/entity_epoch.py",
                "playgrad/entity_policy.py",
                "playgrad/overlaps.py",
                "playgrad/levels.py",
            )
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = rescore(args.run)
    write(args.out / "corrected.json", result)
    print(result["training"]["decisions"], result["agreement"])
