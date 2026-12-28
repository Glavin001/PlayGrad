"""Check successful native prefixes on scalar PlanarLevel, without changing the locked sample."""

import argparse
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts.kinetix_matrix_policy import signature
from scripts.positive_cases import PANEL, SOURCES, targets
from scripts.positive_replay import load as load_archived

PRIOR = Path("reports/positive-controls")
CAMERA = Path("reports/kinetix-camera")
ROOT = Path("reports/planar-positive")
SOLVER = ("playgrad/levels.py", "playgrad/planar.py", "playgrad/planar_kernels.py")


def original_schedules(root):
    """Use all winners, including cases the historical MuJoCo port missed."""
    panel = targets()
    registry = read(PRIOR / "summary.json")
    if registry["selection_sha256"] != sha(PRIOR / "selection.json") or any(
        sha(p) != digest for p, digest in registry["sources"].items()
    ):
        raise ValueError("Prior positive-control source changed")
    result = {}
    for name, bank in load_archived(PRIOR):
        if name not in panel:
            continue
        file = f"original/{name}.json"
        archived = read(PRIOR / file)
        if sha(PRIOR / file) != registry["results_sha256"][file] or archived[
            "actions_sha256"
        ] != signature(bank):
            raise ValueError("Changed historical records")
        result[name] = [
            ("archive", i, bank[i], archived["steps"][i], archived["score"][i])
            for i, won in enumerate(archived["won"])
            if won
        ]
    controls = read(root / "inputs.json")
    reference = read(root / "original.json")
    if (
        sha(root / "inputs.json") != reference["inputs_sha256"]
        or sha(root / "actions.npz") != controls["archive_sha256"]
        or sha("locks/sources.txt") != reference["source"]
        or any(sha(path) != controls["sources"][label] for label, path in SOURCES.items())
        or set(panel) != set(result)
        or set(panel) != set(reference["levels"])
        or set(panel) != set(controls["levels"])
    ):
        raise ValueError("Different supplemental inputs")
    with np.load(root / "actions.npz", allow_pickle=False) as bank:
        for name, locked in panel.items():
            entry = controls["levels"][name]
            native = reference["levels"][name]
            a = bank[name]
            if (
                entry["locked_actions_sha256"] != locked
                or signature(a) != entry["actions_sha256"]
                or native["actions_sha256"] != entry["actions_sha256"]
            ):
                raise ValueError("Inconsistent commands")
            for i in native["wins"]:
                available = entry["available_decisions"][i]
                if i in native["unfinished"] or not 1 <= native["steps"][i] <= available <= 256:
                    raise ValueError("Invalid winning prefix")
                result[name].append(
                    ("probe", i, a[i, :available], native["steps"][i], native["return"][i])
                )
    return result


def execute(level, source, index, actions, native_steps, native_score):
    state = level.reset()
    if not 1 <= native_steps <= len(actions) <= 256:
        raise ValueError("Missing commands")
    for a in actions:
        state = level.step(state, a)
        if not np.isfinite(state["q"] + state["v"] + [state["score"]]).all():
            raise ValueError("Nonfinite scalar state")
        if state["terminated"] or state["truncated"]:
            break
    event = state["event"]
    if (
        event not in (-1, 0, 1)
        or bool(event) != state["terminated"]
        or (not event and state["truncated"] != (state["step"] == 256))
    ):
        raise ValueError("Invalid terminal boundary")
    return {
        "source": source,
        "index": index,
        "actions_sha256": signature(actions),
        "available": len(actions),
        "original_steps": native_steps,
        "original_return": native_score,
        "planar_steps": state["step"],
        "planar_return": state["score"],
        "same_goal_step": event == 1 and state["step"] == native_steps,
        "outcome": {1: "goal", -1: "hazard", 0: "timeout" if state["truncated"] else "prefix_end"}[event],
    }


def check_reset(level, z, name):
    initial = level.reset()
    for key, field in (("q", "pose"), ("v", "velocity")):
        original = z[name + "/reset/" + field][list(level.slots)].ravel()
        np.testing.assert_array_equal(np.float32(initial[key]), original, err_msg=name)
    if initial["step"] != 0 or initial["score"] != 0 or initial["terminated"] or initial["truncated"]:
        raise ValueError("Noncanonical reset")
    return signature(np.float32(initial["q"] + initial["v"]))


def run(root):
    import jax
    import mujoco

    from playgrad.planar import PlanarLevel

    src = [
        *SOLVER,
        "scripts/positive_planar.py",
        "scripts/positive_cases.py",
        "reference/positive_controls.py",
        "reference/kinetix_matrix_long.py",
        "locks/sources.txt",
        PRIOR / "summary.json",
        CAMERA / "probes.npz",
    ]
    inputs = {str(path): sha(path) for path in src}
    locked = read(PANEL)["sources"]
    if any(inputs[path] != locked[path] for path in SOLVER):
        raise ValueError("Planar source differs from the locked panel")
    if inputs[str(CAMERA / "probes.npz")] != read(CAMERA / "measurements.json")["probes_sha256"]:
        raise ValueError("Changed canonical reset archive")
    controls = original_schedules(root)
    records = {}
    with np.load(CAMERA / "probes.npz", allow_pickle=False) as archive:
        for name, selected in controls.items():
            level = PlanarLevel(name)
            reset = check_reset(level, archive, name)
            matches = [execute(level, *item) for item in selected]
            hits = [r for r in matches if r["outcome"] == "goal"]
            records[name] = {
                "reset_qv_sha256": reset,
                "original_wins": len(matches),
                "shared": len(hits),
                "same_step": sum(r["same_goal_step"] for r in matches),
                "results": matches,
            }
            print(name, "shared", len(hits), "of", len(matches), flush=True)
    if inputs != {str(path): sha(path) for path in src}:
        raise ValueError("Simulation source drift")
    write(
        root / "planar.json",
        {
            "backend": PlanarLevel.backend,
            "sources": inputs,
            "levels": records,
            "versions": {"jax": jax.__version__, "mujoco": mujoco.__version__},
            "panel_sha256": sha(PANEL),
            "original_sha256": sha(root / "original.json"),
            "original_positives": sum(bool(v["original_wins"]) for v in records.values()),
            "shared_positives": sum(bool(v["shared"]) for v in records.values()),
            "same_step_positives": sum(bool(v["same_step"]) for v in records.values()),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=ROOT)
    run(parser.parse_args().source)
