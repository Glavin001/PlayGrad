"""Validate portable finite-difference references without compiling or submitting anything."""
import argparse
from pathlib import Path

from playgrad.files import read,sha,write
from playgrad.windows import HORIZONS, OBJECTIVES, SCALES
from scripts.control_windows import summarize

ROOT = Path("reports/windows")


def materialize(path, root=ROOT):
    panel=read(path)
    if (panel["backend"]!="mujoco_cpu" or panel["directions"]!=100 or panel["adjoint"]
        or panel["scales"]!=list(SCALES) or panel["seed"]!=53421 or panel["errors"]):
        raise ValueError(f"Unexpected measurements in {path}")
    specs=read("reports/families.json")["levels"]
    for name,row in panel["levels"].items():
        if row["manifest_sha256"]!=specs[name]["manifest_sha256"]:
            raise ValueError(f"Package mismatch for {name}")
        record=dict(level=name,backend="mujoco_cpu",seed=53421,horizons=list(HORIZONS),n=100,
                    scales=list(SCALES),manifest=row["manifest_sha256"],finite_differences=row["measurements"])
        target=root/name/"windows.json"
        if target.exists():
            if read(target)!=record:
                raise ValueError(f"Different references for {name}")
        else:
            write(target,record)


def verify(record, name, spec):
    if (record["backend"]!="mujoco_cpu" or record["level"]!=name or record["seed"]!=53421 or
        record["n"]!=100 or record["horizons"]!=list(HORIZONS) or record["scales"]!=list(SCALES)
        or record["manifest"]!=spec["manifest_sha256"]):
        raise ValueError(f"Unverified protocol or model for {name}")
    groups=record["finite_differences"]
    if set(groups)!={f"{what}_{h}" for what in OBJECTIVES for h in HORIZONS}:
        raise ValueError(f"Missing horizon or objective on {name}")
    for label,measurements in groups.items():
        if set(measurements)!={str(i) for i in spec["active"]}:
            raise ValueError(f"Wrong bindings on {name} {label}")
        for r in measurements.values():
            if not (0<=r["significant"]<=r["nonzero"]<=r["stable"]<=r["samples"]==100 and
                    0<=r["switches"]<=100):
                raise ValueError(f"Invalid reference counts on {name} {label}")
    return groups


def inventory(root=ROOT):
    specs=read("reports/families.json")["levels"]
    if set(specs)!=set(read("locks/inventory.json")["kinetix"]):
        raise ValueError("Scope changed")
    rows,missing,hashes={},[],{}
    for name,spec in specs.items():
        path=root/name/"windows.json"
        if not path.is_file():
            missing.append(name)
            continue
        rows[name]=dict(measurements=verify(read(path),name,spec))
        hashes[name]=sha(path)
    return dict(backend="mujoco_cpu",adjoint=False,complete=len(rows),missing=missing,files=hashes,
                summary=summarize(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--import-panel",action="append",type=Path,default=[])
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    for source in args.import_panel:
        materialize(source)
    result=inventory()
    if args.out:
        write(args.out,result)
    for name in result["missing"]:
        print(name)
    if args.out and result["missing"]:
        raise SystemExit(1)
