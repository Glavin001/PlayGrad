"""Independent fixed-weight follow-up on the unresolved planar Gears interval."""
from pathlib import Path
import numpy as np

from playgrad.files import read, sha, write
from playgrad.planar import PlanarLevel
from scripts.planar_long import batch
from scripts.refine_intervals import estimate, panel, signature, SEEDS, BOOTSTRAP, FIXED


def main():
    name = "l/gears"
    source = Path("reports/refined/original/l/gears.json")
    original = read(source)
    actions = panel(name)
    if original["actions_sha256"] != signature(actions):
        raise ValueError("Gears actions differ")
    level = PlanarLevel(name)
    results = []
    for part in np.split(actions, len(actions)//25):
        steps, events, _, reward = batch(level, part)
        results.append((steps, events == 1, reward.sum(axis=1)))
        print(len(results), flush=True)
    steps, won, returns = [np.concatenate(r) for r in zip(*results, strict=True)]
    baseline = read("reports/planar/long.json")["levels"][name]
    if "".join(map(str, won[:FIXED].astype(int))) != baseline["port_success_mask"][:FIXED]:
        raise ValueError("Deterministic anchors changed")
    row = estimate(name, np.array(list(original["wins"])) == "1", won)
    print(row)
    write("reports/planar/gears.json", dict(level=name, original=sha(source), backend=level.backend,
          schedule=signature(actions), seeds=SEEDS, bootstrap=BOOTSTRAP, deterministic_anchors=FIXED,
          sources={name:sha(name) for name in ("scripts/planar_gears.py", "scripts/planar_long.py",
                   "scripts/refine_intervals.py", "playgrad/planar.py", "playgrad/planar_kernels.py")},
          result=row, steps=steps.tolist(), wins="".join(map(str, won.astype(int))), score=returns.tolist()))


if __name__ == "__main__":
    main()
