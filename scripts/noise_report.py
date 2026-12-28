"""Is NablaPO's fixed action noise a weakness? Applies the decision rule that docs/stability-journal.md fixed before the runs.

python -m scripts.noise_report FILE... [--out FILE]
FILE is an output of reference.noise_test. The rule reads original Kinetix only. NablaEngine results are shown beside it.
"""
import argparse
import json
from pathlib import Path

import numpy as np

NABLA, PPO = "NablaPO + NablaEngine", "PPO + NablaEngine"
MARGIN, AT, NEED = 20., .2, 2  # points, noise level, policies per method and games


def drops(rows, scene, method, level=AT):
    """Points each policy loses against its own noiseless result. A policy that does not win without noise is left out."""
    return [100. - 100. * r["wins"][str(level)] for r in rows if r["scene"] == scene and r["method"] == method and r["wins"]["0.0"] == 1]


def decide(rows):
    games, scenes = {}, sorted({r["scene"] for r in rows})
    for s in scenes:
        a, b = drops(rows, s, NABLA), drops(rows, s, PPO)
        if min(len(a), len(b)) < NEED:
            games[s] = dict(verdict="too few policies", nablapo=len(a), ppo=len(b))
            continue
        d = float(np.mean(a) - np.mean(b))
        games[s] = dict(nablapo_drop=float(np.mean(a)), ppo_drop=float(np.mean(b)), extra=d, nablapo=len(a), ppo=len(b),
                        verdict="more fragile" if d >= MARGIN else "holds up better" if d <= -MARGIN else "about equal")
    v = [g["verdict"] for g in games.values()]
    counted = [g for g in games.values() if "extra" in g]
    if v.count("more fragile") >= 2:
        out = "NablaPO is more fragile: recommend step 2"
    elif len(counted) < NEED or "more fragile" in v:
        out = "inconclusive"
    elif sum(g["verdict"] == "about equal" and min(g["nablapo_drop"], g["ppo_drop"]) >= MARGIN for g in counted) * 2 > len(counted):
        out = "the games are hard at this noise: recommend keeping 0.2"
    else:
        out = "not a weakness: recommend stopping"
    return dict(games=games, outcome=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    rows = [r for f in a.files for r in json.loads(f.read_text())["rows"]]
    for r in sorted(rows, key=lambda r: (r["simulator"], r["scene"], r["method"], r["seed"])):
        print(f"{r['simulator']:8s} {r['scene'][2:]:17s} {r['method']:22s} s{r['seed']} " + " ".join(f"{k}:{100 * v:5.1f}" for k, v in r["wins"].items())
              + ("" if r["wins"]["0.0"] == 1 else "   left out: no win without noise"))
    result = decide([r for r in rows if r["simulator"] == "kinetix"])
    print(json.dumps(result, indent=1))
    if a.out:
        a.out.write_text(json.dumps(dict(rows=rows, **result), indent=1))


if __name__ == "__main__":
    main()
