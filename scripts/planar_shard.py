"""Optional independent tail workers for scripts.planar_long. One CPU each.

The main process handles the leading part, all scalar rechecks and aggregation.
Reserve disjoint level ranges at the tail. Publish only fully calibrated results.
"""
from pathlib import Path
import sys
from unittest.mock import patch

from playgrad.files import read, sha
from scripts.planar_long import PlanarLevel, ROOT, batch, port


def main(index, count):
    if not 0 <= index < count:
        raise ValueError("Invalid worker index")
    lock = read(ROOT/"sources.json")
    if any(sha(key) != expected for key, expected in lock.items()):
        raise ValueError("Different main worker sources")
    # Work in reverse. Never overwrite any result already claimed by the leader.
    names = read("locks/inventory.json")["kinetix"]
    base = read("reports/kinetix_matrix_long.json")["levels"]
    queue = [x for x in names if x.startswith("l/") and base[x]["status"] != "outside_gate"]
    shard = ROOT/f"tail-{index}"
    with patch.object(port, "Level", PlanarLevel), patch.object(port, "batch", batch):
        for name in queue[::-1][index::count]:
            if (ROOT/"port"/(name+".json")).exists():
                continue
            port.run(name, shard, Path("runs/planar-matrix/cpu"))
            if "error" in read(shard/(name+".json")):
                raise ValueError(name)
            if any(sha(key) != expected for key, expected in lock.items()):
                raise ValueError("Worker inputs changed")
            for suffix in (".npz", ".json"):
                path = ROOT/"port"/(name+suffix)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.hardlink_to(shard/(name+suffix))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
