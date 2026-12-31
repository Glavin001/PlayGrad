"""Automated check of the levels: do the stored winning commands still reach the goal in original Kinetix?

python -m reference.replay_wins [LEVEL or SIZE ...] [--wins docs/level-check.json]     (CPU, no training; environment: .venv-kinetix)
Plays the stored commands of each level from its start and exits with 1 if one no longer ends in the game's goal event.
After a deliberate change to a level or to the physics, `reference/level_check.py` searches for new commands.
"""
import argparse
import json
from pathlib import Path
import time

from reference.level_check import Original, single


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("levels", nargs="*", help="names, or sizes s, m, l. Default: every level with stored commands")
    p.add_argument("--wins", type=Path, default=Path(__file__).parents[1] / "docs/level-check.json")
    p.add_argument("--files", type=Path, help="level files to test instead of Kinetix's own, as for level_check")
    a = p.parse_args()
    wins = {n: r["commands"] for n, r in json.loads(a.wins.read_text()).items() if r["commands"]}
    names = [n for n in wins if not a.levels or n in a.levels or n[0] in a.levels]
    assert names and all(x in wins or x in "sml" for x in a.levels), "unknown level, or one without stored commands"
    sim, plays, bad, start = Original(files=a.files), {}, [], time.monotonic()

    for name in names:
        group, data, _ = sim.level(name)
        if group not in plays:
            plays[group] = single(sim, group)
        ok, end = plays[group](data, wins[name])
        if not ok:
            bad.append(name)
        print("ok  " if ok else "FAIL", name, f"ends at decision {end} of {len(wins[name])}", flush=True)
    print(f"{len(names) - len(bad)} of {len(names)} levels reach the goal, {time.monotonic() - start:.0f} s", *bad)
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
