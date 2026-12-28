"""Lock all nine H4 selections before requesting any additional development starts."""
import json
from pathlib import Path
import tomllib

import numpy as np

from playgrad.files import read, sha
from reference.h4_dense import FRESH_SEED, GAPS, LEVEL, summarize, transitions, weights

ROOT = Path("reports/dense/selection")
LOCK = ROOT/"selected.json"
REGISTERED = Path("configs/experiments/locked.toml")
SEEDS = (92, 93, 94)
METHODS = ("nablapo", "ppo", "shac")
EXTRA_SEED = 730593
COUNT = 100


def publish(path, record):
    """One new file. A rerun must never overwrite a selection or result."""
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as dst:
        dst.write(text+"\n")


def protocol():
    spec = tomllib.loads(REGISTERED.read_text())
    registered = read("reports/research.json")
    if (registered["settings"] != spec or registered["inputs"][str(REGISTERED)] != sha(REGISTERED)):
        raise ValueError("Research seed registration drifted")
    reserved = {*spec["training_seeds"], spec["validation_seed"], spec["confirmation_seed"]}
    if (reserved.intersection((*SEEDS, EXTRA_SEED, FRESH_SEED)) or EXTRA_SEED == FRESH_SEED
            or spec["validation"]["confirmation"] != COUNT
            or spec["validation"]["starts"] != len(GAPS)):
        raise ValueError("Invalid panel or reserved research seed")
    return spec["shared"]


def paths(method, seed):
    if method not in METHODS or seed not in SEEDS:
        raise ValueError("Outside the preregistered cohort")
    if method == "nablapo" and seed == 92:
        return Path("reports/modal/critic-replay-001/task"), Path("reports/critic-audit/dense.json")
    return Path(f"reports/modal/dense-{method}-{seed}/task"), Path(f"reports/dense/{method}-{seed}/dense.json")


def check_run(method, seed, run):
    shared = protocol()
    trial = read(run/"trial.json")
    cfg = read(run/"config.json")
    v = cfg["values"]
    if (trial["method"], trial["seed"], trial["objective"], trial["decisions"],
            trial["updates"], trial["horizon"], trial["worlds"], trial["noise"], trial["uninterrupted"],
            trial["reset_pool"]) != (method, seed, "kinetix_native", 65536, 256, shared["horizon"],
            shared["worlds"], shared["sigma"], True, "fixtures/variants.json"):
        raise ValueError("Incompatible trial")
    if (v["task.env"], v["task.family"], v["run.seed"], v["run.updates"],
            v["learner.num_envs"], v["learner.window.horizon"]) != ("thrust", "playgrad_cuda", seed, 256, 32, 8):
        raise ValueError("Unexpected training configuration")
    if method == "ppo":
        task = cfg["task"]
        p = cfg["ppo"]
        if (p["gamma"], p["sigma"], p["matched"], p["learn_sigma"]) != (
                shared["gamma"], shared["sigma"], True, False):
            raise ValueError("Unmatched PPO")
    else:
        task = json.loads((run/"run.jsonl").read_text().splitlines()[0])["task"]
        if (v["learner.gamma"], v["learner.window.act_noise"], v["learner.targets.enabled"]) != (
                shared["gamma"], shared["sigma"], method == "nablapo"):
            raise ValueError("Unmatched native method")
        if method == "nablapo" and v["learner.targets.lr"] != .003:
            raise ValueError("Rate ablations are ineligible")
    if (task["objective"], task["variants_sha256"], task["episode_limit"]) != (
            "kinetix_native", sha("fixtures/variants.json"), 256):
        raise ValueError("Unexpected resets or native reward")
    net = read(run/"policy_spec.json")["network"]
    if (net["hidden"], net["activation"], net["hist_dim"], net["input_norm"], net["action_dim"]) != (
            shared["actor"], shared["activation"], 4, True, 1):
        raise ValueError("Incompatible policy")
    return trial


def peak(wins):
    """Include initialization and retain the earliest member of a tie."""
    if len(wins) != 257 or any(type(n) is not int or not 0 <= n <= len(GAPS) for n in wins):
        raise ValueError("Expected 257 complete score counts")
    best = max(wins)
    return dict(update=wins.index(best), wins=best, ties=wins.count(best), final_wins=wins[-1])


def select(method, seed):
    run, path = paths(method, seed)
    trial = check_run(method, seed, run)
    report = read(path)
    stages = report["stages"]
    if (report["level"], report["backend"], report["fresh_seed"], len(stages),
            report["level_sha256"], report["sources_sha256"], report["policy_spec_sha256"]) != (
            LEVEL, "kinetix_jax2d_cpu", FRESH_SEED, 257,
            sha(f"upstream/Kinetix/kinetix/levels/{LEVEL}.json"), sha("locks/sources.txt"), sha(run/"policy_spec.json")):
        raise ValueError("The original-runtime scoring panel changed")
    if report["transitions"] != transitions(stages):
        raise ValueError("Inconsistent transitions")
    for u, stage in enumerate(stages):
        name = f"full_{u:06d}.npz" if u else "actor_000000.npz"
        if (stage["update"], stage["decisions"], stage["snapshot"], stage["snapshot_sha256"]) != (
                u, 256*u, name, sha(run/"ckpt"/name)):
            raise ValueError(f"Checkpoint mismatch at {u}")
        rows = stage["fresh"]["rows"]
        if (len(rows) != len(GAPS) or stage["fresh"] != summarize(rows)
                or [r["gap"] for r in rows] != GAPS.tolist()):
            raise ValueError("Incomplete or changed selection panel")
        for j, row in enumerate(rows):
            event = row["event"]
            if (event not in (-1, 0, 1) or row["variant"] != j or row["success"] != (event == 1)
                    or row["hazard"] != (event == -1) or row["terminated"] != bool(event)
                    or row["truncated"] != (event == 0) or not 1 <= row["steps"] <= 256
                    or (not event and row["steps"] != 256)):
                raise ValueError("Invalid event at selection")
    pick = peak([s["fresh"]["successes"] for s in stages])
    stage = stages[pick["update"]]
    snapshot = run/"ckpt"/stage["snapshot"]
    weights(snapshot, pick["update"])
    return dict(method=method, seed=seed, **pick, checkpoint=str(snapshot),
                checkpoint_sha256=stage["snapshot_sha256"], curve=str(path), curve_sha256=sha(path),
                trial_sha256=sha(run/"trial.json"), config_sha256=sha(run/"config.json"),
                policy_spec_sha256=sha(run/"policy_spec.json"), first_starts=trial["first_starts"])


def build():
    picks = []
    for seed in SEEDS:
        same_seed = [select(method, seed) for method in METHODS]
        if any(p["first_starts"] != same_seed[0]["first_starts"] for p in same_seed):
            raise ValueError(f"Different first reset IDs at seed {seed}")
        for p in same_seed:
            p.pop("first_starts")
        picks.extend(same_seed)
    inputs = (REGISTERED, ROOT/"protocol.md", Path("locks/sources.txt"), Path("fixtures/variants.json"),
              Path("fixtures/h4-reset.json"), Path("scripts/h4_select.py"),
              Path("reference/h4_selected.py"), Path("reference/h4_curve.py"),
              Path("reference/h4_dense.py"), Path("playgrad/inference.py"))
    return dict(protocol="h4-development-v1", selection_seed=FRESH_SEED, evaluation_seed=EXTRA_SEED,
                starts=COUNT, selections=picks, inputs={str(p):sha(p) for p in inputs})


def verify(expected):
    if not LOCK.is_file() or sha(LOCK) != expected:
        raise ValueError("Missing lock or wrong expected digest")
    locked = read(LOCK)
    if build() != locked:
        raise ValueError("Selection drift after lock")
    return locked["selections"]


if __name__ == "__main__":
    publish(LOCK, build())
    print(LOCK, sha(LOCK))
