"""Order and inspect CPU builds. Reuse requires a real x86 library and matching case."""
from collections import defaultdict
from pathlib import Path
import argparse
import json

from playgrad.files import read, sha, write


def inventory(packages=Path("runs/families"),cache=Path("runs/cache-families")):
    models=read("reports/families.json")["levels"]
    levels=read("locks/inventory.json")["kinetix"]
    if set(models)!=set(levels):
        raise ValueError("Model inventory differs from pinned levels")
    results={}
    keys=defaultdict(list)
    for level in levels:
        model=models[level]
        if sha(packages/level/"manifest.json")!=model["manifest_sha256"]:
            raise ValueError(f"Unverified package {level}")
        keys[model["library_signature"]].append(level)
        meta=cache/level/"family.json"
        result=results[level]=dict(complete=False,manifest_sha256=model["manifest_sha256"])
        if not meta.is_file():
            continue
        try:
            data=read(meta)
            if (not data["completed"] or data["actual_backend"]!="nvcc" or data["level"]!=level
                    or data["manifest_sha256"]!=model["manifest_sha256"]
                    or data["model"]["library_signature"]!=model["library_signature"]):
                continue
            lib=data["library"]
            path=cache/lib["library"]
            if path.parent!=cache or path.name!=f"libdk_g1_sm_89_{lib['key']}.so" or path.is_symlink():
                raise ValueError("Invalid library path")
            with path.open("rb") as stream:
                header=stream.read(20)
                if header[:6]!=b"\x7fELF\x02\x01" or header[18:20]!=b"\x3e\x00":
                    raise ValueError("Unexpected target")
            result.update(complete=True,cache_hit=not lib["built"],seconds=data["seconds"],
                          key=lib["key"],sha256=sha(path),bytes=path.stat().st_size)
        except (KeyError,ValueError,OSError,json.JSONDecodeError) as exc:
            result["error"]=str(exc)
    groups=sorted(keys.values(), key=lambda g:(not any(results[k]["complete"] for k in g),-len(g)))
    queue=[k for g in groups for k in g if not results[k]["complete"]]
    ready=[r for r in results.values() if r["complete"]]
    return dict(levels=results,queue=queue,compiled=len(ready),total=len(results),
                distinct_keys=len({r["key"] for r in ready}),cache_hits=sum(r["cache_hit"] for r in ready),
                seconds=sum(r["seconds"] for r in ready),gpu_execution=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    data=inventory()
    if args.out:
        write(args.out,data)
    for key in data["queue"]:
        print(key)
