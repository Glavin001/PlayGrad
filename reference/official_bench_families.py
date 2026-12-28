"""Linux CPU checks for the original-simulator adapters, in separate DMC and Brax environments."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import official_nabla as bench

OUT = Path("reports/official/families/bench")


def probe(name):
    """Exercise the actual scoring loop with a one-layer zero-output interface fixture."""
    from nablapo.policy import Policy
    from nablapo.policy.spec import FORMAT

    evaluate, native_name, versions = bench.original_scorer(name)
    info = bench.read(OUT / "cpu.json")["tasks"][name]
    obs, nu = info["obs"], info["nu"]

    class Fixture(Policy):
        steps = 0

        def act(self, history, goal):
            bench.require(history.shape == (1, obs) and np.isfinite(history).all(), "bad input")
            self.steps += 1
            return super().act(history, goal)

        def targets(self, action, base=None):
            u = super().targets(action, base)
            bench.require(u.shape == (1, nu) and np.isfinite(u).all(), "bad control")
            return u

    fixture = Fixture(
        {
            "format": FORMAT,
            "network": {"family": "mlp"},
            "control": info["control"],
            "observation": {"hist_dim": obs, "goal_dim": 0},
        },
        {"net/0/w": np.zeros((obs, nu), np.float32), "net/0/b": np.zeros(nu, np.float32)},
    )
    scores = evaluate(native_name, fixture, bench.EPISODES, bench.SEED)
    bench.require(
        fixture.steps > 0 and len(scores) == bench.EPISODES and np.isfinite(scores).all(),
        "incomplete or nonfinite episodes",
    )
    return {
        "task": name,
        "fixture": "zero policy in normalized units",
        "evaluator": evaluate.__name__,
        "env": native_name,
        "versions": versions,
        "evaluator_sha256": bench.SHA[bench.DMC],
        "seed": bench.SEED,
        "episodes": bench.EPISODES,
        "decisions": fixture.steps,
        "fixture_returns": list(map(float, scores)),
        "interface_sha256": bench.digest(OUT / "cpu.json"),
    }


def score_verified(directory):
    """Post-receipt entry point for an exported final EMA. No cloud access."""
    verified = bench.read(directory / "verified.json")
    result = bench.score_original(verified["task"], directory / "policy")
    bench.require(
        result["provenance"]["checkpoint_sha256"] == verified["actor_sha256"],
        "wrong final checkpoint",
    )
    path = directory / "original.json"
    if path.exists():
        bench.require(bench.read(path)["returns"] == result["returns"], "changed canonical returns")
    else:
        with path.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", nargs="+", choices=bench.FAMILY_TASKS)
    mode.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.score:
        print(score_verified(args.score))
    else:
        for name in args.probe:
            result = probe(name)
            (OUT / f"{name}.probe.json").write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n"
            )
            print(name, result["decisions"], flush=True)
