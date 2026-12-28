"""Paired development contrasts for frozen H4 snapshots, excluding the archived run."""

import argparse
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts.h4_critic_eval import BOOT, DRAWS, ci, samples

UPDATES = (128, 140, 160, 256)
PAIRS = ((128, 140), (140, 160), (160, 256), (128, 256))


def measures(a):
    # Starts share exact initial geometry and indexed continuation shocks.
    # Aged states already depend on their policy's trajectories and survival.
    sel = a["age"] == 0
    ids = a["index"][sel]
    np.testing.assert_array_equal(ids, np.arange(24))
    v = a["value"][sel].astype(float)
    observed = a["mc_finite"][sel].astype(float).mean(1)
    goals = (a["mc_event"][sel] == 1).mean(1)
    q = a["action_one_step"][sel, :, 0]
    first = a["action_finite"][sel].astype(float).mean(2)
    regret = first.max(1) - first[ids, q.argmax(1)]
    return {
        "prediction": v,
        "return": observed,
        "goal_rate": goals,
        "bias": v - observed,
        "absolute_error": abs(v - observed),
        "regret": regret,
        "forced_full_minus_zero": first[:, 2] - first[:, 0],
        "proxy_full_minus_zero": q[:, 2].astype(float) - q[:, 0],
    }


def summarize(x):
    return {
        "mean": float(x.mean()),
        "ci95": ci(x, np.arange(len(x))),
        "increased": int((x > 1e-6).sum()),
        "decreased": int((x < -1e-6).sum()),
    }


def compare(root):
    info = read(root / "wiring.json")
    run = Path(info["run"])
    base = None
    panels = {}
    sources = {}
    for step in UPDATES:
        out = root / f"replay-{step}"
        native = read(out / "native.json")
        result = read(out / "evaluation.json")
        if result["update"] != step or native["update"] != step:
            raise ValueError("snapshot mismatch")
        if (
            result["checkpoint"] != info["rows"][step - 1]["snapshot"]
            or sha(run / f"ckpt/full_{step:06d}.npz") != result["checkpoint"]
        ):
            raise ValueError("checkpoint does not belong to this replay")
        for name, digest in result["traces"].items():
            if sha(out / name) != digest:
                raise ValueError("native traces changed")
        design = {
            k: v
            for k, v in native.items()
            if k not in ("update", "seconds", "paths", "states")
        }
        if base is None:
            base = design
        if design != base:
            raise ValueError("incompatible calibration designs")
        a = samples(out)
        obs = a["obs"][a["age"] == 0]
        if step == UPDATES[0]:
            initial = obs
        np.testing.assert_array_equal(initial, obs)
        sources[str(step)] = sha(out / "evaluation.json")
        panels[step] = measures(a)
        np.testing.assert_allclose(
            panels[step]["regret"].mean(),
            result["groups"]["0"]["finite"]["ranking"]["mean_regret"],
            atol=1e-12,
        )
    return {
        "scope": "Paired differences, later minus earlier, on identical H4 development reset states",
        "run": str(run),
        "source": sources,
        "wiring": sha(root / "wiring.json"),
        "code": sha(__file__),
        "bootstrap_seed": BOOT,
        "draws": DRAWS,
        "pairs": [
            {
                "before": i,
                "after": j,
                "changes": {
                    k: summarize(panels[j][k] - panels[i][k]) for k in panels[i]
                },
            }
            for i, j in PAIRS
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    write(a.root / "paired.json", compare(a.root))
