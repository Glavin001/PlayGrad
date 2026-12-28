"""Apply the same scalar controls check to the live original policy prefixes."""

import argparse
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts.kinetix_matrix_policy import signature
from scripts.positive_planar import CAMERA, ROOT, SOLVER, check_reset, execute


def live_wins(root):
    record = read(root / "live.json")
    native = record["continuous"]
    name = record["level"]
    if (
        sha(root / "live_commands.npz") != record["archive_sha256"]
        or sha("reports/kinetix_sfl_original.json") != record["source_sha256"]
        or sha("reference/positive_sfl.py") != record["collector_sha256"]
        or sha("reference/kinetix_sfl_prefix.py") != record["record_sha256"]
        or sha("reference/kinetix_sfl_port.py") != record["prepare_sha256"]
    ):
        raise ValueError("Changed live SFL inputs")
    with np.load(root / "live_commands.npz", allow_pickle=False) as z:
        commands = z["commands"]
    if signature(commands) != native["actions_sha256"]:
        raise ValueError("Changed native controls")
    result = []
    for i in native["wins"]:
        n = record["available_decisions"][i]
        if i in native["unfinished"] or not 1 <= native["steps"][i] <= n <= 256:
            raise ValueError("Invalid continuous success")
        result.append(("live", i, commands[i, :n], native["steps"][i], native["return"][i]))
    return name, result


def run(root):
    from playgrad.planar import PlanarLevel

    name, wins = live_wins(root)
    previous = read(root / "planar.json")
    if any(sha(p) != previous["sources"][p] for p in SOLVER):
        raise ValueError("Solver drift")
    level = PlanarLevel(name)
    with np.load(CAMERA / "probes.npz", allow_pickle=False) as z:
        reset = check_reset(level, z, name)
    if reset != previous["levels"][name]["reset_qv_sha256"] or previous["levels"][name]["results"]:
        raise ValueError("Different canonical reset or unexpected overlap")
    rows = [execute(level, *args) for args in wins]
    result = {
        "level": name,
        "source_sha256": sha(__file__),
        "live_sha256": sha(root / "live.json"),
        "base_sha256": sha(root / "planar.json"),
        "reset_qv_sha256": reset,
        "original_wins": len(rows),
        "shared": sum(r["outcome"] == "goal" for r in rows),
        "same_step": sum(r["same_goal_step"] for r in rows),
        "results": rows,
    }
    write(root / "live_planar.json", result)
    print(name, "shared", result["shared"], "of", len(rows), "same step", result["same_step"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    run(p.parse_args().root)
