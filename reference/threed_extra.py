"""Independent Chromium snapshots for a second seed and a seed-42 scoring trace."""

import asyncio
import sys
from pathlib import Path

from threed import export

from playgrad.files import write


async def main(names):
    root = Path("reports/threed")
    if not names:
        names = sorted(f.stem for f in root.glob("base_3d_*.json"))
    for name in names:
        for case, seed in (("scoring", 42), ("seed13", 13)):
            rows = await export(name, seed, case == "scoring")
            for row in rows:
                row.pop("environment")
                row.pop("metrics")
                row["entities"] = [
                    e
                    for e in row["entities"]
                    if e["type"] in ("target", "goal", "enemy", "coin", "checkpoint")
                ]
            print(name, case, rows[-1]["score"], flush=True)
            write(root / case / (name + ".json"), rows)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
