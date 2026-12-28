"""Recompute pooled hand-designed scores from exact per-level win counts."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts.kinetix_sfl_fetch import HASHES, REPO, REVISION, checkpoint

ATTEMPTS = 20
SCORES = {"sfl-paper": {"s": .42, "m": .32, "l": .11, "all": .22},
          "sfl-1m-envs": {"s": .70, "m": .43, "l": .18, "all": .33}}


def original_rows(text, names):
    """The original example emits rates to two decimals. k/20 is lossless."""
    rows = {}
    for line in text.splitlines():
        if line.startswith(("s/", "m/", "l/")):
            name, rate = line.split()
            x = float(rate)*ATTEMPTS
            if name in rows or abs(x-round(x)) > 1e-8 or not 0 <= x <= ATTEMPTS:
                raise ValueError(f"Invalid rate line {line}")
            rows[name] = round(x)
    if list(rows) != names:
        raise ValueError("Unexpected level set or evaluation order")
    mean = float(text.strip().splitlines()[-1].split()[-1])
    if abs(mean-sum(rows.values())/(ATTEMPTS*len(rows))) > .000501:
        raise ValueError("Inconsistent upstream mean")
    return rows


def port_rows(root, agent, size, names):
    raw = read(root/f"{size}-cpu.json")
    arr = np.load(root/f"{size}-actions.npy", allow_pickle=False)
    if (raw["checkpoint"] != agent or raw["legacy_entity_id"] != (agent == "sfl-paper")
            or raw["attempts"] != ATTEMPTS or set(raw["levels"]) != set(names)
            or arr.shape != (256, ATTEMPTS, len(names), 6) or arr.dtype != np.int8):
        raise ValueError("Unexpected port configuration")
    for i, name in enumerate(names):
        row = raw["levels"][name]
        if hashlib.sha256(arr[:, :, i].tobytes()).hexdigest() != row["actions_sha256"]:
            raise ValueError("Invalid action trace")
        outcome, steps = np.array(row["outcome"]), np.array(row["steps"])
        if (outcome.shape != (ATTEMPTS,) or steps.shape != (ATTEMPTS,) or
                np.any((steps < 1) | (steps > 256)) or np.any((outcome == 0) & (steps != 256))
                or not np.isin(outcome, [-1, 0, 1]).all() or np.sum(outcome == 1) != row["wins"]
                or row["scalar_check_max_abs"] > 1e-5):
            raise ValueError("Invalid port episode")
        valid = np.arange(256)[:, None] < steps
        a = arr[:, :, i]
        if (np.any(a[~valid] != -1) or np.any(a[valid] < 0) or
                np.any(a[valid] >= [3, 3, 3, 3, 2, 2])):
            raise ValueError("Invalid action categories or padding")
    return raw


def summarize(rows, published, detail, port):
    n = len(rows)
    total = n*ATTEMPTS
    wins = sum(x["original"] for x in rows.values())
    result = dict(levels=n, attempts=total, original_wins=wins, original=wins/total,
                  readme=published, checkpoint_card=detail, original_minus_readme=(wins/total)-published)
    if port:
        deltas = np.array([x["port"]-x["original"] for x in rows.values()])
        result.update(port_wins=int(wins+deltas.sum()), port=(wins+int(deltas.sum()))/total,
                      port_minus_original=int(deltas.sum())/total, mean_absolute_level_gap=float(abs(deltas).mean()/ATTEMPTS),
                      levels_over_five_points=int((abs(deltas) > 1).sum()),
                      both_nonzero=sum(x["original"] > 0 and x["port"] > 0 for x in rows.values()),
                      both_zero=sum(x["original"] == 0 and x["port"] == 0 for x in rows.values()))
    return result


def report(port):
    inventory = read("locks/inventory.json")["kinetix"]
    revision = next(row.split()[1] for row in Path("locks/sources.txt").read_text().splitlines()
                    if row.startswith("FLAIROx/Kinetix "))
    sources = ["upstream/Kinetix/examples/example_pretrained.py", "upstream/Kinetix/configs/eval/eval_all.yaml",
               "upstream/Kinetix/kinetix/util/eval_utils.py", "upstream/Kinetix/kinetix/util/learning.py",
               "locks/kinetix-linux-aarch64.txt"]
    if port:
        sources.extend(["reference/kinetix_sfl_port.py", "scripts/kinetix_sfl_cpu.py", "playgrad/levels.py",
                        "playgrad/physics.py", "locks/core-linux-aarch64.txt"])
    data = dict(huggingface=REPO, revision=REVISION, kinetix_commit=revision, attempts_per_level=ATTEMPTS,
                source_sha256={path:sha(path) for path in sources},
                evaluator="examples/example_pretrained.py", prng_key=1,
                scope="74 hand-designed levels only. Published values are rounded. No training.", agents={})
    for agent, hashes in HASHES.items():
        root = checkpoint(agent)
        config = read(root/"config.json")
        detail = config["evaluation"]["hand_designed"]
        legacy = config["model"]["legacy_entity_id"]
        if legacy != (agent == "sfl-paper") or detail["num_levels"] != 74 or detail["attempts_per_level"] != ATTEMPTS:
            raise ValueError("Unexpected checkpoint metadata")
        levels, scores = {}, {}
        for size in "sml":
            names = [name for name in inventory if name.startswith(size+"/")]
            original = original_rows((root/f"{size}.txt").read_text(), names)
            subset = {name:dict(original=wins) for name, wins in original.items()}
            if port:
                raw = port_rows(root/"manifolds", agent, size, names)
                data.update(mujoco=raw["version"], jax=raw["jax"])
                for name, row in raw["levels"].items():
                    subset[name].update(port=row["wins"], scalar_check_max_abs=row["scalar_check_max_abs"],
                                        actions_sha256=row["actions_sha256"],
                                        outcomes="".join({0:"T", -1:"L", 1:"W"}[v] for v in row["outcome"]))
            levels.update(subset)
            scores[size] = summarize(subset, SCORES[agent][size], detail[size], port)
        scores["all"] = summarize(levels, SCORES[agent]["all"], detail["all"], port)
        data["agents"][agent] = dict(sha256=hashes, legacy_entity_id=legacy, scores=scores, wins_by_id=levels)
        print(agent, scores["all"])
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-only", action="store_true")
    args = parser.parse_args()
    path = "reports/kinetix_sfl_original.json" if args.original_only else "reports/kinetix_sfl.json"
    write(path, report(not args.original_only))
