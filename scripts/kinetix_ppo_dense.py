"""Audit the original Kinetix PPO panel and publish policies without live training state."""

import argparse
import json
import os
import shutil
from pathlib import Path

from playgrad.files import read, sha, write

ARCHIVE = Path("reports/original-ppo")
RELEASE = Path("reports/original-ppo-dense")
META = (
    "config.json",
    "initial.json",
    "metrics.jsonl",
    "state_schema.json",
    "states.jsonl",
    "evaluation.json",
)
CODE = (
    "reference/kinetix_ppo.py",
    "reference/kinetix_ppo_state.py",
    "reference/kinetix_ppo_eval.py",
    "scripts/kinetix-ppo-dense.sh",
    "scripts/kinetix-ppo-eval.sh",
    "scripts/kinetix_ppo_dense.compose.yaml",
)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check(predicate, label):
    if not predicate:
        raise ValueError(f"Invalid dense Kinetix PPO evidence: {label}")


def check_policy(path, light, names, expected):
    """Cross-check actual Flax weights against each local live state before publication."""
    import jax
    import numpy as np
    from flax.serialization import msgpack_restore

    net = msgpack_restore(light.read_bytes())
    tree, _ = jax.tree_util.tree_flatten_with_path(net)
    indices = {name: i for i, name in enumerate(names) if name.startswith(".train_state.params[")}
    check(len(tree) == len(indices) and sum(x.size for _, x in tree) == expected, "policy size")
    with np.load(path, allow_pickle=False) as data:
        for key, x in tree:
            name = ".train_state.params" + jax.tree_util.keystr(key)
            y = data[f"arr_{indices[name]}"]
            check(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), name)


def audit(root, *, full):
    cfg, original = [read(p / "config.json") for p in (root, ARCHIVE)]
    for k in ("random_hash", "log_save_path"):
        cfg.pop(k)
        original.pop(k)
    check(cfg == original and cfg["num_updates"] == 32, "changed training parameters")
    init, old_init = [read(p / "initial.json") for p in (root, ARCHIVE)]
    for k in ("source", "seed", "envs", "steps", "parameters"):
        check(init[k] == old_init[k], k)
    results, old = [read(p / "evaluation.json") for p in (root, ARCHIVE)]
    for k in ("attempts", "evaluation_seed", "dense_reward_scale", "steps", "level"):
        check(results[k] == old[k], k)
    stages, states = results["checkpoints"], rows(root / "states.jsonl")
    metrics, prior = [rows(p / "metrics.jsonl") for p in (root, ARCHIVE)]
    check(len(stages) == len(states) == len(metrics) + 1 == len(prior) + 1 == 33, "missing updates")
    names = read(root / "state_schema.json")
    for group in (
        "train_state.params",
        "train_state.opt_state",
        "env_state",
        "last_obs",
        "last_done",
        "extra",
        "hstate",
        "rng",
        "update_step",
    ):
        check(any(k.startswith("." + group) for k in names), "missing " + group)
    previous = {s["update"]: s for s in old["checkpoints"]}
    matches, shared, scores = [], [], []
    for i, (s, state) in enumerate(zip(stages, states, strict=True)):
        check(
            s["update"] == state["update"] == i and state["optimizer_steps"] == 32 * i,
            f"upstream update {i}",
        )
        check(s["decisions"] == state["decisions"] == 2048 * i, f"decisions {i}")
        check(state["roundtrip"] and state["leaves"] == len(names), f"state schema {i}")
        if full:
            path = root / "full" / f"state-{i}.npz"
            check(
                path.stat().st_size == state["bytes"] and sha(path) == state["sha256"],
                f"state digest {i}",
            )
            check_policy(path, root / f"model-{i}.msgpack", names, init["parameters"])
        filename = f"model-{i}.msgpack"
        digest = metrics[i - 1]["checkpoint"] if i else init["initial"]
        check(sha(root / filename) == s["sha256"] == digest, f"policy {i}")
        if i:
            m = metrics[i - 1]
            check(m["update"] == i and m["decisions"] == 2048 * i, f"training update {i}")
            if m["completed_episode_means"] == prior[i - 1]["completed_episode_means"]:
                matches.append(i)
        wins = s["episode_solve_rates"] * results["attempts"]
        check(abs(wins - round(wins)) < 1e-5 and 0 <= wins <= results["attempts"], f"wins {i}")
        scores.append(round(wins))
        if i in previous:
            ref = previous[i]
            check(ref["sha256"] == sha(ARCHIVE / filename), f"archived policy {i}")
            same = digest == ref["sha256"]
            fields = ("episode_solve_rates", "episode_returns", "episode_lengths")
            shared.append(
                dict(update=i, same_weights=same, same_scores=all(s[k] == ref[k] for k in fields))
            )
    return dict(
        policy_count=len(stages),
        decisions=stages[-1]["decisions"],
        optimizer_steps=states[-1]["optimizer_steps"],
        roundtrips=len(states),
        full_state_bytes=sum(state["bytes"] for state in states),
        matches=shared,
        identical_training_metrics=matches,
        wins=scores,
        attempts=results["attempts"] * len(stages),
        train_seconds=stages[-1]["train_s"],
        evaluation_seconds=sum(s["eval_s"] for s in stages),
        peak_training_rss_kib=max(m["rss_kib"] for m in metrics),
        sha256={f: sha(f) for f in CODE},
        evidence={f: sha(root / f) for f in META},
    )


def publish(root, dest):
    result = audit(root, full=True)
    dest.mkdir(parents=True, exist_ok=False)
    for name in META:
        shutil.copyfile(root / name, dest / name)
    identical = {r["update"] for r in result["matches"] if r["same_weights"]}
    for i in range(result["policy_count"]):
        name = f"model-{i}.msgpack"
        if i in identical:
            (dest / name).symlink_to(os.path.relpath(ARCHIVE / name, dest))
        else:
            shutil.copyfile(root / name, dest / name)
    check(audit(dest, full=False) == result, "published output")
    write(dest / "audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dest", type=Path, nargs="?", default=RELEASE)
    args = parser.parse_args()
    publish(args.run, args.dest)
