"""Summarize reference/level_check.py: python scripts/level_check_report.py RESULTS_DIR [--out docs/level-check.json]

RESULTS_DIR/kinetix and RESULTS_DIR/nabla hold one JSON (and one NPZ with panel paths) per level.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(root):
    rows = {}
    for f in sorted(Path(root).rglob("*.json")):  # a level can have several searches. Any verified win counts
        r = json.loads(f.read_text())
        if "error" in r:
            continue
        old = rows.setdefault(r["level"], {})
        if "panel" in r:
            old.update(panel=r["panel"], steps=r["panel_steps"], xy=f.with_suffix(".npz"))
        old["tries"] = old.get("tries", 0) + r["tries"]
        if r["won"] and r["decisions"] < old.get("decisions", 999):
            old.update(decisions=r["decisions"], commands=r["commands"])
    return rows


def compare(a, b):
    """Panel outcomes, and how far apart the bodies are after 5 decisions and at the end of the shorter episode."""
    x, y = (np.array(r["panel"]) for r in (a, b))
    p, q = (np.load(r["xy"])["xy"] for r in (a, b))
    last = np.minimum(a["steps"], b["steps"]) - 1
    far = np.linalg.norm(p - q, axis=-1).max(-1)  # (script, decision)
    row = np.arange(len(far))
    return dict(wins=[int((x == 1).sum()), int((y == 1).sum())], same_outcome=int((x == y).sum()),
                apart_after_5=float(np.median(far[row, np.minimum(4, last)])), apart_at_end=float(np.median(far[row, last])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    k, n = load(a.root / "kinetix"), load(a.root / "nabla")
    out = {}
    for name in sorted(k):
        row = out[name] = dict(original=k[name].get("decisions"), nabla=n.get(name, {}).get("decisions"))
        if "panel" in k[name] and "panel" in n.get(name, {}):
            row.update(compare(k[name], n[name]))
        row["commands"] = k[name].get("commands")
        print(name, {x: round(v, 3) if isinstance(v, float) else v for x, v in row.items() if x != "commands"})
    both = [r for r in out.values() if "wins" in r]
    print(len(out), "levels, won in the original:", sum(r["original"] is not None for r in out.values()),
          "won in NablaEngine:", sum(r["nabla"] is not None for r in out.values()),
          "| panel in both:", len(both), "within 5 points:", sum(abs(r["wins"][0] - r["wins"][1]) <= 5 for r in both),
          "same outcome per script:", round(np.mean([r["same_outcome"] for r in both]), 1) if both else None)
    if a.out:
        a.out.write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
