"""Offline qualification inventory. There is deliberately no batch submitter."""
import tomllib
from collections import defaultdict
from pathlib import Path

from .coverage import inventory_rows
from .files import read, sha, write


def groups(models, width):
    # Place equal build inputs together so a single transfer covers both levels.
    by_key = defaultdict(list)
    for name, row in models.items():
        if not row["packed"]:
            raise ValueError(f"Model unavailable: {name}")
        by_key[row["library_signature"]].append(name)
    return partition(by_key, width)


def partition(by_key, width):
    # First fit by decreasing group size. Split only groups larger than the cap.
    bins = []
    for names in sorted(by_key.values(), key=lambda g: (-len(g), g[0])):
        for i in range(0, len(names), width):
            chunk = names[i:i+width]
            for existing in bins:
                if len(existing)+len(chunk) <= width:
                    existing.extend(chunk)
                    break
            else:
                bins.append(chunk)
    return bins


def build_plan(limits, out):
    config = tomllib.loads(limits.read_text())
    width = config["max_models"]
    if (config["gpu"] != "L4" or config["max_calls_per_job"] != 1 or config["retries"] != 0
            or config["max_run_seconds"] != 600 or config["work_seconds"] != 540
            or type(width) is not int or not 1 <= width <= 8 or config["max_seconds_per_model"] != 100
            or width*100+60 > config["work_seconds"]):
        raise ValueError("Unsupported compute limits")
    ids = inventory_rows(read("locks/inventory.json"))
    models = read("reports/families.json")["levels"]
    player = {name:variant for name,variant in ids.items() if name.startswith("player1/")}
    if {"kinetix/"+k for k in models} != ids.keys()-player.keys():
        raise ValueError("Incomplete inventory")
    cases = []
    for name, variant in player.items():
        cases.append(dict(task=name, variant=variant, reference="original_chromium",
                          check="player_matrix", backend="cpu", runs_on="local"))
    batches = groups(models, width)
    for i, batch in enumerate(batches):
        cases.append(dict(check="family-probe", id=f"physics-{i+1:02}", levels=batch, engine="candidate",
                          runs_on="modal", inputs={k:models[k]["manifest_sha256"] for k in batch},
                          unique_libraries=len({models[k]["library_signature"] for k in batch}),
                          limits=config, projected_usd=.1764, reservation_usd=1.))
    result = dict(schema=1, dry_run=True, phase="qualification", suite="all", limits_sha256=sha(limits),
                  inputs={path:sha(path) for path in ("locks/inventory.json","reports/families.json",
                          "fixtures/hashes.json","scripts/gpu_worker.py","scripts/families_gpu.py")},
                  cases=cases, totals=dict(player_local=len(player), kinetix_models=len(models),
                  possible_gpu_calls=len(batches), maximum_function_compute_usd=round(.1764*len(batches),4)),
                  scope="Short replay, RGB and sensitivity diagnostics only. Stage each selected bundle separately.",
                  outstanding=["Full original fidelity and contact modes","Distributional procedural checks",
                               "Long horizon gradients","Visual transfer and held-out policies"])
    write(out,result)
    return result
