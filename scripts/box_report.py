"""Verify matched archived GPU windows and compare their first step to stock MuJoCo."""

from pathlib import Path

import numpy as np

from playgrad.families import digest
from playgrad.files import read, sha, write
from playgrad.levels import Level
from playgrad.windows import SCALES, measure, references
from scripts.device_coverage import classify, require
from scripts.half_cheetah_primitive import NAMES, primitive
from scripts.window_report import validate_arrays

ROOT = Path("reports/modal")
DEST = Path("reports/half-cheetah")
RUNS = {
    "default": "kinetix-check-fd",
    "primitive": "half-cheetah-box-001",
    "single": "kinetix-check-01",
}
SHARED = (
    "playgrad/windows.py",
    "playgrad/engine.py",
    "playgrad/levels.py",
    "playgrad/overlaps.py",
    "scripts/windows.py",
    "Dockerfile.cuda",
    "locks/sources.txt",
    "locks/cuda-linux-x86_64.txt",
)
INPUTS = ("command", "direction", "bindings", "components")


def checked(run, check):
    base = ROOT / run
    receipt = read(base / "receipt.json")
    plan = read(base / "reservation.json")["plan"]
    (job,) = plan["jobs"]
    require(
        receipt["status"] == "completed"
        and not receipt["protocol_violation"]
        and receipt["seconds"] <= 600
        and receipt["gpu"] == job["gpu"] == "L4"
        and job["engine"] == "candidate"
        and job["check"] == check,
        "invalid receipt",
    )
    for name in NAMES:
        for suffix in (
            ["family.json"] if check == "family-probe" else ["windows.json", "references.npz"]
        ):
            key = f"levels/{name}/{suffix}"
            require(receipt["hashes"][key] == sha(base / key), "receipt does not match file")
    return plan, {k: receipt[k] for k in ("seconds", "gpu", "execution_estimate_usd", "billed_usd")}


def first_reference(level, arrays):
    """The same selected component and three scales as windows.run, one decision."""
    commands = arrays["command"][0]
    direction = arrays["direction"][0]
    state = level.reset()

    def step(actions):
        velocity = []
        modes = []
        for action, component in zip(actions, arrays["components"], strict=True):
            path = []

            def capture(_q, _v, contacts, path=path):
                path.append(tuple(sorted(map(tuple, contacts))))

            outcome = level.step(state, action, on_substep=capture)
            velocity.append(outcome["v"][component])
            modes.append((*path, outcome["event"]))
        return np.array(velocity), modes

    center, mode = step(commands)
    plus, minus, changes = [], [], []
    for scale in SCALES:
        hi, a = step(commands + scale * direction)
        lo, b = step(commands - scale * direction)
        changes.append([x != z or y != z for x, y, z in zip(a, b, mode, strict=True)])
        plus.append(hi)
        minus.append(lo)
    changes = np.asarray(changes)
    idx, fd = references(center, np.array(plus), np.array(minus), changes)
    return center, idx, fd, changes


def aggregate(records):
    output = {}
    for key, row in records.items():
        cells = list(row["by_binding"].values())
        summary = {
            field: sum(c[field] for c in cells)
            for field in (
                "samples",
                "stable",
                "agreement",
                "strong",
                "same_sign",
                "switches",
                "nonzero",
                "numeric_gate",
            )
        }
        summary["stable_disagreement"] = summary["stable"] - summary["agreement"]
        output[key] = summary
    return output


def matched(x, y):
    for k in INPUTS:
        np.testing.assert_array_equal(x[k], y[k], err_msg="different " + k)

    def paired(a, b):
        return {
            "both": int((a & b).sum()),
            "default_only": int((a & ~b).sum()),
            "primitive_only": int((~a & b).sum()),
            "neither": int((~a & ~b).sum()),
        }

    def agreement(z, label):
        index = z[label + "_index"]
        fd = z[label + "_fd"][np.maximum(index, 0), np.arange(len(index))]
        return (index >= 0) & (np.abs(z[label + "_ad"] - fd) <= 0.001 + 0.05 * np.abs(fd))

    return {
        key[:-3]: paired(agreement(x, key[:-3]), agreement(y, key[:-3]))
        for key in x
        if key.endswith("_ad")
    }


def collect():
    stock, t0 = checked(RUNS["default"], "family-windows")
    variant, t1 = checked(RUNS["primitive"], "box-windows")
    checked(RUNS["single"], "family-probe")
    for key in SHARED:
        require(stock["files"][key] == variant["files"][key], key)
    catalog = read("reports/families.json")["levels"]
    builds = read(DEST / "preflight.json")["builds"]
    levels = {}
    initial = {}
    overlaps = {}
    first_difference = {}
    for name, build in zip(NAMES, builds, strict=True):
        info = catalog[name]
        library = build["library"]
        require(
            build["level"] == name
            and variant["official"]["libraries"] == {library["library"]: build["sha256"]}
            and info["target"] == build["model"]["target"]
            and info["target"]["engine"] == "1.1.0",
            "unexpected library",
        )
        case = stock["files"][f"runs/families/{name}/case.json"]
        require(case == variant["files"][f"runs/half-cheetah/{name}/case.json"], "case changed")
        levels[name] = {"case_sha256": case}
        default = Level(name)
        alternative = primitive(Level(name))
        data = {}
        previous = read(ROOT / RUNS["single"] / "levels" / name / "family.json")
        for key, plan, model, level, folder in [
            ("default", stock, info, default, "families"),
            ("primitive", variant, build["model"], alternative, "half-cheetah"),
        ]:
            base = ROOT / RUNS[key] / "levels" / name
            row = read(base / "windows.json")
            package = f"runs/{folder}/{name}"
            require(
                row["level"] == name
                and row["manifest"] == plan["files"][package + "/manifest.json"]
                and model["xml_sha256"] == plan["files"][package + "/model.xml"],
                "model mismatch",
            )
            require(digest(level.xml) == model["xml_sha256"], "CPU model drift")
            if key == "default":
                require(
                    row["manifest"] == info["manifest_sha256"] == previous["manifest_sha256"],
                    "old manifest",
                )
            else:
                require(
                    row["manifest"] == build["manifest_sha256"]
                    and row["key"] == library["key"]
                    and row["library_signature"] == model["library_signature"]
                    and row["variant"] == "nativeccd=disable",
                    "wrong primitive",
                )
            arrays = base / "references.npz"
            records = validate_arrays(arrays, row, info["active"])
            with np.load(arrays, allow_pickle=False) as saved:
                data[key] = dict(saved)
            z = data[key]
            if name == NAMES[0]:
                initial[key] = z
            else:
                for k in INPUTS:
                    np.testing.assert_array_equal(z[k], initial[key][k])
                overlaps[key] = [k for k in sorted(z) if not np.array_equal(z[k], initial[key][k])]
                first_difference[key] = {}
                for field in ("center", "signature"):
                    changed = np.flatnonzero((z[field] != initial[key][field]).any(axis=(1, 2)))
                    first_difference[key][field] = int(changed[0]) + 1 if changed.size else None
            sign = z["signature"][0, :, 1:].reshape(len(z["bindings"]), 2, -1)
            require(
                (sign[:, 0, :] == -1).all() and np.isin(sign, [-1, 15, 30]).all(),
                "unexpected contacts",
            )
            counts = np.stack([(sign[:, 1, :] == p).sum(1) for p in (15, 30)], axis=1)
            single = previous if key == "default" else row
            checks = {str(r["binding"]): classify(r) for r in single["sensitivities"]}
            require(sorted(map(int, checks)) == info["active"], "missing sensitivities")
            levels[name][key] = {
                "arrays_sha256": sha(arrays),
                "manifest": row["manifest"],
                "warnings": row["warnings"],
                "bwd_calls": row["diagnostics"]["bwd_calls"],
                "center_counts_2_and_4": int((counts == [2, 4]).all(axis=1).sum()),
                "single_probe": checks,
                "windows": aggregate(records),
            }
        levels[name]["paired_agreement"] = matched(data["default"], data["primitive"])
        center, index, fd, changes = first_reference(default, data["default"])
        for key, z in data.items():
            diff = abs(z["center"][0, 0] - center)
            cross = measure(index, fd, z["selected_velocity_1_ad"], changes)
            del cross["numeric_gate"]  # This separate CPU comparison pools the four bindings.
            levels[name][key]["vs_stock_mujoco_at_1"] = {
                "mean_abs_velocity": float(diff.mean()),
                "max_abs_velocity": float(diff.max()),
                "p95_abs_velocity": float(np.percentile(diff, 95)),
                "ad_vs_mujoco_fd": cross,
            }
    return {
        "runs": RUNS,
        "time": {"default": t0, "primitive": t1},
        "same_source_files": list(SHARED),
        "standard_easy_array_differences": overlaps,
        "standard_easy_first_difference": first_difference,
        "levels": levels,
    }


if __name__ == "__main__":
    write(DEST / "gpu.json", collect())
