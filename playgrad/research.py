"""Offline experiment registration. No credentials, remote API or submission loop."""
import hashlib
import json
from pathlib import Path
import tomllib

from .coverage import inventory_rows
from .files import read, sha, write

SPEC = Path("configs/experiments/locked.toml")
BUDGET = Path("configs/budgets/research.toml")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def registration(experiments=SPEC, limits=BUDGET):
    policy = tomllib.loads(experiments.read_text())
    cap = tomllib.loads(limits.read_text())
    if (cap != dict(gpu="L4", max_run_seconds=600, work_seconds=540, max_calls_per_job=1,
                    retries=0, resume=False) or sha(limits) != sha(BUDGET)):
        raise ValueError("Unknown or unsafe research limits")
    if sha(experiments) != sha(SPEC):
        raise ValueError("Research design differs from the registered revision")
    seeds = policy["training_seeds"]
    if len(set(seeds + [policy["validation_seed"],policy["confirmation_seed"]])) != 7:
        raise ValueError("Overlapping seeds")
    inventory = sorted(inventory_rows(read("locks/inventory.json")))
    exclude = set(policy["withheld"])
    if not exclude.issubset(inventory):
        raise ValueError("Unknown withheld game")
    files = [SPEC,BUDGET,Path("locks/inventory.json"),Path("fixtures/hashes.json"),
             Path("playgrad/research.py"),Path("playgrad/ppo.py"),Path("playgrad/shac.py"),
             Path("playgrad/visual_policy.py"),Path("scripts/native_trial.py")]
    configs = {}
    for method, file in [("ppo","ppo"),("shac","shac"),("nablapo","small")]:
        path = Path("configs")/(file+".toml")
        files.append(path)
        source = tomllib.loads(path.read_text())
        if method == "ppo":
            params = {k:source[k] for k in ("lr","lam","clip","epochs","minibatches","grad_clip",
                                             "value_coef","entropy_coef","learn_sigma")}
        elif method == "nablapo":
            params = source["learner"]["targets"]
        else:
            params = source["learner"]["optim"]
        configs[method] = dict(**policy["shared"], settings=params, source=str(path))
    configs["rgb"] = policy["visual"]
    cells = []
    def add(task, method, seed, tests, **options):
        cell = dict(task=task, method=method, seed=seed, hypotheses=tests, options=options,
                    limits=cap, config_sha256=digest(configs[method]))
        cells.append(dict(id=digest(cell)[:24], **cell))
    for task in policy["panel"]:
        for seed in seeds:
            for method in ("ppo","shac","nablapo"):
                add(task,method,seed,["H1","H2"] + (["H6"] if method=="nablapo" else []),
                    scripted_trigger=task=="player1/base_3d_aim")
    for seed in seeds[:3]:
        for method in ("ppo","nablapo"):
            for diversity in policy["diversity"]:
                add("procedural/mixed",method,seed,["H3"],levels_per_size=diversity)
            for paired in (False,True):
                add("demo/ball_edge",method,seed,["H5"],paired=paired,simulation_calls=65536)
        for scope in ("all","withheld"):
            for teacher in ("scratch","ppo","nablapo"):
                add("visual/"+scope,"rgb",seed,["H4"],teacher=teacher)
    if len({row["id"] for row in cells}) != len(cells):
        raise ValueError("Duplicate research cells")
    design = dict(schema=1, phase="research", dry_run=True, backend="modal", cells=cells,
                  inputs={str(p):sha(p) for p in files}, settings=policy, configurations=configs,
                  evaluation=inventory, visual_training={"all":[i for i in inventory if i.startswith("player1/")],
                  "withheld":[i for i in inventory if i.startswith("player1/") and i not in exclude]},
                  kinetix_training="generated only", eligible=False,
                  blockers=["Incomplete task qualification", "Independent transfer target and calibration pending",
                            "Dedicated research workers and frozen checkpoints unavailable"])
    return dict(registration_sha256=digest(design), **design)


def plan(out, experiments=SPEC, limits=BUDGET):
    data = registration(experiments, limits)
    write(out,data)
    return data


def verify_plan(path):
    data = read(path)
    if digest(data) != digest(registration()):
        raise ValueError("Research plan or registered inputs changed")
    if not data["eligible"]:
        raise ValueError("Frozen evaluation unavailable. " + ". ".join(data["blockers"]))
    raise ValueError("No validated research checkpoint manifest")
