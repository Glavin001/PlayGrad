"""Compare historical one-step alternatives on the exact deterministic original-game panel."""
from pathlib import Path
import argparse
import numpy as np

from playgrad.files import read,sha,write
from reference.h4_dense import BATCH,simulator,summarize


def score(root, selected=None):
    history = read("reports/critic-audit/dense.json")["stages"]
    data = read(root/"steps.json")
    evaluate = simulator()
    arms = data["arms"]
    results = {}
    for stage in data["rows"]:
        u = stage["update"]
        if selected and u not in selected:
            continue
        path = root/f"actors_{u:06d}.npz"
        if (sha(path)!=stage["sha256"] or stage["before"]!=history[u-1]["snapshot_sha256"]
                or stage["after"]!=history[u]["snapshot_sha256"]):
            raise ValueError("Inconsistent sources")
        with np.load(path) as z:
            def params(name):
                return ([z[f"{name}/['obs_norm'][{j}]"] for j in range(2)] +
                        [z[f"{name}/['net'][{i}][{j}]"] for i in range(3) for j in range(2)])
            rows = {}
            for first in range(0,len(arms),BATCH):
                names = arms[first:first+BATCH]
                batch = evaluate([params(n) for n in names])
                rows.update({k:summarize(v) for k,v in zip(names,batch,strict=True)})
        for k,index in [("base",u-1),("actual",u)]:
            if rows[k]!=history[index]["fresh"]:
                raise ValueError(f"Anchor differs from original data at {index}")
        results[u] = rows
        print(u, {k:v["successes"] for k,v in rows.items()},flush=True)
    write(root/"original.json",dict(source=sha(root/"steps.json"),stages=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--updates",nargs="+",type=int)
    a=p.parse_args()
    score(a.root,a.updates)
