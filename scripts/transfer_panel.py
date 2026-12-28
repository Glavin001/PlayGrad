"""Lock, then verify, exact-layout transfer of released-recipe Kinetix learners."""
from pathlib import Path
import os
import argparse
from collections import Counter

import numpy as np

from playgrad.files import read, sha, write

ROOT = Path("reports/official/cross-level")
INVENTORY = Path("locks/inventory.json")
JOBS = ("transfer-h4-001", "transfer-h4-matched-001", "transfer-h4-disk-001",
        "transfer-wheel-001", "transfer-arm-001")
LARGE_JOB = "transfer-large-001"
LARGE = ROOT/"large"
if os.environ.get("PLAYGRAD_PANEL") == "large":
    ROOT = LARGE
    JOBS = (LARGE_JOB,)
SOURCE = Path("reference/official_bridge_policy.py")
ACTORS = ("initial", "final")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(jobs=JOBS):
    inventory = read(INVENTORY)
    levels = inventory["kinetix"]
    require(len(set(levels)) == len(levels) == 74 and not inventory["extra"], "Inventory changed")
    runs = {}
    for job in jobs:
        bench = Path("reports/modal")/job/"bench"
        origin = Path("reports/official/results")/job
        verification = read(origin/"verified.json")
        raw = read(origin/"comparison.json")
        spec = read(bench/"policy_spec.json")
        config = read(bench/"config.json")["values"]
        receipt = read(bench.parent/"receipt.json")
        require(raw["complete"] and receipt["status"] == "completed" and not receipt["protocol_violation"]
                and verification == read(bench.parent/"evaluation.json")
                and raw["task"] == verification["task"] == spec["task"]["env"] in levels
                and verification["unique_starts"] == 1 and verification["seed"] == 0,
                "Ineligible source")
        hashes = receipt["hashes"]
        require(sha(bench/"policy_spec.json") == hashes["bench/policy_spec.json"]
                and sha(bench/"config.json") == hashes["bench/config.json"], "Policy changed")
        checkpoints = {}
        for stage in ACTORS:
            record = raw[stage]
            update = record["update"]
            file = f"ckpt/actor_{update:06d}.npz"
            require(update == (0 if stage == "initial" else verification["updates"])
                    and sha(bench/file) == hashes["bench/"+file] == record["actor_sha256"]
                    and (stage == "initial" or record["actor_sha256"] == verification["actor_sha256"]),
                    "Unexpected selection")
            checkpoints[stage] = dict(update=update, sha256=record["actor_sha256"])
        gpu = read(bench.parent/"reservation.json")["plan"]["jobs"][0]["gpu"]
        require(receipt.get("gpu", gpu) == gpu, "GPU mismatch")
        runs[job] = dict(level=raw["task"], gpu=gpu, family=config["task.family"],
                         policy=sha(bench/"policy_spec.json"), receipt=sha(bench.parent/"receipt.json"),
                         observation=spec["network"]["hist_dim"], action=spec["network"]["action_dim"],
                         checkpoints=checkpoints)
    return dict(runs=runs, levels=levels, inventory=sha(INVENTORY), evaluator=sha(SOURCE),
                inference=sha("upstream/NablaPO/src/nablapo/policy/load.py"),
                endpoint="final EMA vs initialization, no selection by score",
                population="all authored levels with exactly matching symbolic flat and continuous layouts",
                reset="one deterministic native reset per level per actor")


def check_lock(root=ROOT):
    locked = read(root/"protocol.json")
    require(locked == manifest((LARGE_JOB,) if root == LARGE else JOBS), "Protocol drift")
    return locked


def verify_episode(path, level, stage, source, layout):
    row = read(path/"native.json")
    tape = path/"native.npz"
    n = row["steps"]
    expected = source["checkpoints"][stage]
    require(sha(tape) == row["trajectory"] and row["level"] == level
            and row["actor"] == expected["sha256"] and row["update"] == expected["update"]
            and row["source"] == sha(SOURCE), "Episode identity mismatch")
    require(row["event"] in {"goal","timeout","hazard"} and row["solved"] == (row["event"] == "goal")
            and 0 < n <= 256 and (row["event"] != "timeout" or n == 256), "Incorrect endpoint")
    with np.load(tape) as z:
        a, r, obs = z["actions"], z["rewards"], z["observations"]
        require(a.shape == (n, layout["action"]) and obs.shape == (n, layout["observation"])
                and r.shape == (n,) and np.isfinite(obs).all() and np.isfinite(r).all()
                and (abs(a)<=1).all(), "Invalid replay")
        np.testing.assert_array_equal(a[0], row["first_action"])
        np.testing.assert_allclose(r.sum(), row["score"], atol=5.e-6, rtol=0)
        require(r[-1] == row["last_reward"], "Reward changed")
    return {key:row[key] for key in ("event","steps","score","trajectory")}


def summarize(root=ROOT):
    lock = check_lock(root)
    layouts = read(root/"layouts.json")
    require(set(layouts) == set(lock["levels"]), "Missing layouts")
    targets = read("reports/families.json")["levels"]
    for name, row in layouts.items():
        require(row["scene"] == read(INVENTORY)["level_files"][name+".json"]
                == sha("upstream/Kinetix/kinetix/levels/"+name+".json"), "Wrong layout source")
    included = set()
    episodes, reports = set(), {}
    for job, source in lock["runs"].items():
        controls = set(targets[source["level"]]["active"])
        cases = {}
        for level, layout in sorted(layouts.items()):
            if any(source[k] != layout[k] for k in ("observation","action")):
                continue
            included.add(level)
            directory = root/"episodes"/job/level
            seen = level == source["level"]
            active = set(targets[level]["active"])
            row = dict(training=seen, active=sorted(active), shared=sorted(controls & active))
            for stage in ACTORS:
                dest = directory/stage
                episodes.add(dest)
                row[stage] = verify_episode(dest,level,stage,source,layout)
                if seen:
                    u = source["checkpoints"][stage]["update"]
                    archive = Path("reports/official/results")/job/f"{u:06d}"
                    require(read(archive/"native.json") == read(dest/"native.json")
                            and sha(archive/"native.npz")==row[stage]["trajectory"], "Training replay drift")
            cases[level] = row
        require(source["level"] in cases, "Missing training level")
        other = [r for r in cases.values() if not r["training"]]
        counts = {stage:dict(Counter(r[stage]["event"] for r in other)) for stage in ACTORS}
        won = [name for name,r in cases.items() if not r["training"] and r["final"]["event"]=="goal"]
        reports[job] = dict(cases=cases, outside_counts=counts, outside_levels=len(other), outside_wins=won,
                            active=sorted(controls), disjoint_wins=[name for name in won if not cases[name]["shared"]])
    require({p.parent for p in (root/"episodes").rglob("native.json")} == episodes
            == {p.parent for p in (root/"episodes").rglob("native.npz")}, "Unexpected episodes")
    return dict(runs=reports, total=len(episodes), incompatible=sorted(set(layouts)-included),
                layouts_sha256=sha(root/"layouts.json"), protocol_sha256=sha(root/"protocol.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    if args.lock:
        path = ROOT/"protocol.json"
        require(not path.exists(), "Protocol already frozen")
        if ROOT == LARGE:
            layouts = read(ROOT.parent/"layouts.json")
            require(sha(ROOT.parent/"layouts.json") == read(ROOT.parent/"summary.json")["layouts_sha256"],
                    "Layouts changed since the original panel")
            write(ROOT/"layouts.json", layouts)
        write(path, manifest())
    else:
        result = summarize()
        write(ROOT/"summary.json", result)
        print(result["total"], "episodes,", len(result["incompatible"]), "incompatible levels")
        for name, data in result["runs"].items():
            print(name, data["outside_counts"], data["disjoint_wins"])
