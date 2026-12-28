"""Per-layout CPU reference slopes. Each record is independent of all other levels."""
import argparse
from collections import Counter
from pathlib import Path
import time

from playgrad.families import unpack
from playgrad.files import read,sha,write
from scripts.windows import local,HORIZONS,SCALES,OBJECTIVES


def inspect(name,folder):
    started=time.monotonic()
    package=folder/name
    level,case,_,info=unpack(package)
    manifest=sha(package/"manifest.json")
    if manifest!=read("reports/families.json")["levels"][name]["manifest_sha256"]:
        raise ValueError("Package is different from the model inventory")
    if name!=level.level_id or [r["binding"] for r in case["probes"]]!=info["active"]:
        raise ValueError("Inconsistent level or binding identity")
    windows=local(level,case,100)
    return dict(seconds=time.monotonic()-started,manifest_sha256=manifest,
                probes=case["probes"],measurements=windows)


def summarize(records):
    result={}
    for h in HORIZONS:
        for what in OBJECTIVES:
            key=f"{what}_{h}"
            count=Counter()
            for level in records.values():
                for row in level["measurements"][key].values():
                    count.update(row)
                    count["bindings"]+=1
                    count["responsive"]+=int(row["nonzero"]>0)
                    count["all_stable"]+=int(row["stable"]==row["samples"])
            result[key]=dict(count)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages",type=Path,default=Path("runs/families"))
    parser.add_argument("--size",choices="sml")
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    names=read("locks/inventory.json")["kinetix"]
    rows,errors={},{}
    for name in names:
        if args.size and not name.startswith(args.size+"/"):
            continue
        try:
            rows[name]=inspect(name,args.packages)
            print(name,round(rows[name]["seconds"],2),flush=True)
        except Exception as exc:
            errors[name]=repr(exc)
            print(name,repr(exc),flush=True)
        write(args.out,dict(backend="mujoco_cpu",seed=53421,scales=SCALES,directions=100,levels=rows,
                            errors=errors,summary=summarize(rows),adjoint=False,
                            sources={f:sha(f) for f in ("playgrad/windows.py","playgrad/levels.py",
                                                       "scripts/windows.py","scripts/control_windows.py")}))
    if errors:
        raise SystemExit(1)


if __name__=="__main__":
    main()
