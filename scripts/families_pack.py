"""Build isolated transfer packages and inventory real NablaEngine code-generation signatures."""
import argparse
from pathlib import Path

import numpy as np

from playgrad.families import REPRESENTATIVES, compare, cpu_rows, model_info, native_rows, package, unpack
from playgrad.files import read, write, sha
from playgrad.levels import Level
from playgrad.motion import ACTIONS


def build(out, report, selected=None):
    inventory = read("locks/inventory.json")
    levels = inventory["kinetix"]
    if selected:
        levels = [REPRESENTATIVES.get(selected, selected)]
        if levels[0] not in inventory["kinetix"]:
            raise ValueError(selected)
    records = {}
    with np.load("fixtures/motion.npz", allow_pickle=False) as native:
        for i, name in enumerate(levels, 1):
            record = records[name] = {"packed": False}
            try:
                raw = sha(Path("upstream/Kinetix/kinetix/levels")/(name+".json"))
                if raw != inventory["level_files"][name+".json"]:
                    raise ValueError("Source hash mismatch")
                level = Level(name)
                info = model_info(level)
                reference = {}
                comparisons = {}
                for k, (label, action) in enumerate(ACTIONS.items()):
                    original = native_rows(level, native[name][k])
                    cpu = cpu_rows(level, action, len(native[name][k]))
                    reference[label] = dict(mujoco=cpu, jax2d=original)
                    comparisons[label] = compare(level, cpu, original)
                case = package(out/name, level, info, ACTIONS, reference)
                unpack(out/name)
                record.update(info, packed=True, original_sha256=raw,
                              manifest_sha256=sha(out/name/"manifest.json"),
                              probes=case["probes"], cpu_vs_jax2d=comparisons)
            except Exception as exc:
                record["error"] = repr(exc)
                print(name, exc, flush=True)
            if i % 10 == 0:
                print("Packaged", i, "of", len(levels), flush=True)
    ready = [v for v in records.values() if v["packed"]]
    summary = dict(attempted=len(records), packed=len(ready),
                   unique_models=len({r["model_signature"] for r in ready}),
                   unique_unit_sources=len({r["source_sha256"] for r in ready}),
                   unique_libraries=len({r["library_signature"] for r in ready}),
                   active_bindings=sum(len(r["active"]) for r in ready), gpu_verified=0)
    write(report, dict(summary=summary, levels=records, backend="mujoco_cpu",
                       representatives={k:n for k,n in REPRESENTATIVES.items() if n in records},
                       signatures={"model": "MJCF excluding display name, including all physics constants",
                                   "source": "Generated FFI and kernel translation units",
                                   "library": "Generated units, constants, flags, versions and architecture. Excludes nvcc and XLA headers."},
                       limits=["Matching library signatures are potential reuse, not measured cache hits.",
                               "No nvcc or CUDA execution. Harness uses a fresh process per selected model."]))
    print(summary)
    if len(ready) != len(records):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/families"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--select", help="Representative alias or exact level ID")
    args = parser.parse_args()
    build(args.out, args.report or (args.out/"selected.json" if args.select else Path("reports/families.json")),
          args.select)
