"""Evaluate the predeclared layout-compatible worlds in original Kinetix, without port physics."""
import argparse
from pathlib import Path

import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.util.saving import load_from_json_file

from reference import official_bridge_policy as original
from scripts.official_nabla import package_check
from scripts.transfer_panel import check_lock, ROOT, require
from playgrad.files import read, sha, write


def catalog(lock):
    inventory = read("locks/inventory.json")["level_files"]
    levels = {}
    for level in lock["levels"]:
        path = Path("upstream/Kinetix/kinetix/levels")/(level+".json")
        require(sha(path) == inventory[level+".json"], "Scene drift")
        state, fixed, params = load_from_json_file(level)
        env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None,
                               params, fixed, auto_reset=False)
        obs = np.asarray(env.get_obs(state))
        action = np.asarray(env.action_type.noop_action())
        require(obs.ndim == action.ndim == 1 and np.isfinite(obs).all(), "Unsupported tensor")
        levels[level] = dict(observation=obs.size, action=action.size, scene=sha(path))
    return levels


def evaluate(lock, size, out):
    layouts = read(ROOT/"layouts.json")
    steps = {}
    for level in lock["levels"]:
        if level.split("/")[0] != size:
            continue
        items = {name:task for name,task in lock["runs"].items() if all(
            task[key] == layouts[level][key] for key in ("observation","action"))}
        if not items:
            continue
        path = Path("upstream/Kinetix/kinetix/levels")/(level+".json")
        require(sha(path) == layouts[level]["scene"], "Changed scene")
        params, obs, state, step = original.simulation(level)
        require(obs.shape == (layouts[level]["observation"],), "Changed observation")
        # Reuse the JIT only for identical static settings and runtime parameters.
        data = read(path)
        key = repr((data["static_env_params"], data["env_params"]))
        sim = (params, obs, state, steps.setdefault(key, step))
        for name, task in items.items():
            run = Path("reports/modal")/name/"bench"
            for stage, pick in task["checkpoints"].items():
                row = original.episode(run, level, pick["update"], out/name/level/stage, sim)
                require(row["actor"] == pick["sha256"], "Wrong actor")
                print(level, name, stage, row["event"], row["steps"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["catalog","s","m","l"])
    parser.add_argument("--out", type=Path, default=ROOT/"episodes")
    args = parser.parse_args()
    package_check("cheetah-run")
    lock = check_lock()
    if args.part == "catalog":
        layouts = catalog(lock)
        write(ROOT/"layouts.json", layouts)
        print(sorted({(r["observation"],r["action"]) for r in layouts.values()}))
    else:
        evaluate(lock, args.part, args.out)
