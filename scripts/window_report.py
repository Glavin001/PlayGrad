"""Verify the four-horizon CUDA diagnostics, retaining every failed or unstable control."""
from pathlib import Path
import numpy as np

from playgrad.families import PROBE
from playgrad.files import read, sha, write
from playgrad.windows import HORIZONS, OBJECTIVES, SCALES, controls, measure
from scripts.device_coverage import require


def validate_arrays(path, report, bindings, probes=None):
    require(report["n"] == 100 and report["horizons"] == list(HORIZONS)
            and report["scales"] == list(SCALES) and report["seed"] == 53421
            and report["backend"] == "nabla_cuda" and report["cache_hit"]
            and report["diagnostics"]["bwd_calls"] > 0
            and sha(path) == report["arrays_sha256"], "Mismatched protocol or arrays")
    records = report["windows"]
    require(set(records) == {f"{name}_{h}" for h in HORIZONS for name in OBJECTIVES}, "Missing horizon")
    with np.load(path, allow_pickle=False) as data:
        if probes is not None:
            expected = controls(dict(probe=PROBE, probes=probes))
            for key, reference in zip(("command", "direction", "bindings", "components"), expected, strict=True):
                np.testing.assert_array_equal(data[key], reference)
        keys = data["bindings"]
        np.testing.assert_array_equal(np.sort(keys), np.repeat(sorted(bindings), report["n"]))
        direction = data["direction"]
        require(direction.shape == data["command"].shape == (max(HORIZONS), len(keys), 6)
                and np.isfinite(data["command"]).all() and np.isfinite(data["center"]).all(),
                "Invalid controls or center")
        np.testing.assert_array_equal(np.abs(direction), np.broadcast_to(np.eye(6)[keys], direction.shape))
        for label, row in records.items():
            require(label == f"{row['objective']}_{row['horizon']}" and
                    set(row["by_binding"]) == {str(k) for k in bindings}, "Unexpected binding or measurement")
            require(row["future_max"] <= 1.e-7 and (row["disconnected_max"] or 0.) <= 1.e-7,
                    "Sensitivity to a future or inactive command")
            switched = data[f"switch_{row['horizon']}"]
            index, fd, ad = (data[label+"_"+suffix] for suffix in ("index", "fd", "ad"))
            require(switched.shape == fd.shape == (len(SCALES),len(keys)) and
                    ad.shape == index.shape == keys.shape and np.isfinite(fd).all(), "Malformed finite differences")
            # Re-select the scale using forward differences alone.
            stable = (~switched[1:] & ~switched[:-1] &
                      (np.abs(fd[1:]-fd[:-1]) <= .001+.05*np.abs(fd[:-1])))
            np.testing.assert_array_equal(index, np.where(stable.any(axis=0),stable.argmax(axis=0),-1))
            for binding, saved in row["by_binding"].items():
                use = keys == int(binding)
                require(saved == measure(index[use],fd[:,use],ad[use],switched[:,use]), "Statistics changed")
    return records


def gather(root=Path("reports")):
    catalog = read(root/"families.json")["levels"]
    require(set(catalog) == set(read("locks/inventory.json")["kinetix"]), "Inventory drift")
    rows = {}
    for ticket in sorted((root/"modal").glob("*/receipt.json")):
        folder = ticket.parent
        plan = read(folder/"reservation.json")["plan"]
        job, = plan["jobs"]
        receipt = read(ticket)
        if job["check"] != "family-windows" or receipt["status"] != "completed":
            continue
        require(not receipt["protocol_violation"] and receipt["seconds"] <= 600, "Deadline violation")
        for name in job["levels"]:
            require(name not in rows, "Duplicate derivative records")
            base = folder/"levels"/name
            for f in ("windows.json","references.npz"):
                require(receipt["hashes"][f"levels/{name}/{f}"] == sha(base/f), "Archive mismatch")
            data = read(base/"windows.json")
            require(data["level"] == name and data["manifest"] == catalog[name]["manifest_sha256"]
                    == plan["files"][f"runs/families/{name}/manifest.json"], "Wrong model")
            windows = validate_arrays(base/"references.npz",data,catalog[name]["active"],catalog[name]["probes"])
            rows[name] = dict(run=folder.name, bindings=catalog[name]["active"],
                              arrays_sha256=data["arrays_sha256"], warnings=data["warnings"], windows=windows)
    return rows


def summarize(rows):
    summary = {}
    for target in OBJECTIVES:
        for horizon in HORIZONS:
            label = f"{target}_{horizon}"
            cells = [item for row in rows.values() for item in row["windows"][label]["by_binding"].values()]
            totals = {field:sum(c[field] for c in cells) for field in
                      ("samples","stable","agreement","switches","strong","same_sign","nonzero","numeric_gate")}
            totals["bindings"] = len(cells)
            summary[label] = totals
    return summary


def report(root=Path("reports")):
    rows = gather(root)
    summary = summarize(rows)
    missing = sorted(set(read("locks/inventory.json")["kinetix"]) - rows.keys())
    write(root/"windows/device.json",dict(levels=rows, missing=missing, totals=summary))
    warning = [k for k,row in rows.items() if row["warnings"]]
    matches = {}
    for name, row in sorted(rows.items()):
        matches.setdefault(row["arrays_sha256"], []).append(name)
    duplicates = [group for group in matches.values() if len(group) > 1]
    lines = ["# GPU derivatives across decision windows","",
             f"Verified records for {len(rows)}/74 Kinetix levels. Levels with solver warnings: {len(warning)}. "
             "The [per-binding records](device.json) retain the outcomes and missing IDs. "
             "These are fixed physical diagnostics with NablaEngine 1.1.0, separate from the 1.0.5 learner.",
             "", f"The {len(rows)} named records contain {len(matches)} distinct array archives. Counts below "
             "weight each named binding equally. Levels can share trajectories and the control sampler reuses its "
             "seed. These totals measure coverage and do not give independent trials or confidence intervals.",
             "", "Each binding uses 100 normalized control directions. Both measurements use the same transitions. "
             "Agreement is counted against all directions. A direction requires two adjacent stable scales. "
             "A switch on a third scale can coexist with a stable reference. The sign denominator counts stable slopes "
             "above 0.01 in magnitude. The binding gate requires at least 95% agreement across all trials, 95% sign "
             "agreement on strong slopes, and at least one nonzero adjoint. A zero first-step score is expected before "
             "the distance reset sentinel clears. See the [protocol](README.md) for masks and limitations.",
             "", "| Measurement | Decisions | Stable | Within tolerance / all | Sign agreement | Any switch | Nonzero | Bindings passing |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key,t in summary.items():
        target,h = key.rsplit("_",1)
        lines.append(f"| {target.replace('_',' ')} | {h} | {t['stable']} | {t['agreement']} / {t['samples']} | "
                     f"{t['same_sign']} / {t['strong']} | {t['switches']} | {t['nonzero']} | "
                     f"{t['numeric_gate']} / {t['bindings']} |")
    lines += ["", "## Per-level binding gates", "",
              "Each cell gives bindings passing at 1 / 4 / 8 / 16 decisions. The linked reports include individual "
              "warnings and the hash of the compressed arrays. Run `python -m scripts.window_report` in Linux Docker "
              "to check all receipt hashes, regenerate the controls, reselect the finite-difference scales, and recompute counts.", "",
              "| Level | Bindings | Velocity | Native score | Solver warnings |", "|---|---:|---:|---:|---:|"]
    for name,row in sorted(rows.items()):
        def gates(target):
            return " / ".join(str(sum(x["numeric_gate"] for x in row["windows"][f"{target}_{h}"]["by_binding"].values()))
                              for h in HORIZONS)
        lines.append(f"| [{name}](../modal/{row['run']}/levels/{name}/windows.json) | {len(row['bindings'])} | "
                     f"{gates(OBJECTIVES[0])} | {gates(OBJECTIVES[1])} | {len(row['warnings'])} |")
    if warning:
        lines += ["", "## Solver diagnostics", ""]
        for name in warning:
            for kind, count in rows[name]["warnings"].items():
                lines.append(f"- `{name}` recorded {count} × `{kind}`.")
    if duplicates:
        lines += ["", "## Identical archived arrays", ""]
        lines += ["- " + " and ".join(f"`{name}`" for name in group) for group in duplicates]
    (root/"windows/device.md").write_text("\n".join(lines)+"\n")
    print(len(rows),"verified,",len(missing),"missing,",len(warning),"with warnings")


if __name__ == "__main__":
    report()
