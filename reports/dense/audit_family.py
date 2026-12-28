"""Check the 18 family archives after generating family-summary.json. Run from the repo root."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path("reports")
METHODS = ("nablapo", "shac", "ppo")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def audit(row):
    run = ROOT/"modal"/row["run"]
    if row["status"]!="scored" or digest(run/"receipt.json")!=row["receipt_sha256"]:
        raise ValueError("Unmatched receipt")
    hashes = read(run/"receipt.json")["hashes"]
    method = row["method"]
    counts = {"ppo":{"optimizer":16}, "nablapo":{"opt_targets":4,"opt_critic":4,"opt_actor":0},
              "shac":{"opt_actor":1,"opt_critic":4}}[method]
    for u in range(65):
        full, light = [f"task/ckpt/{k}_{u:06d}.npz" for k in ("full","actor")]
        if any(hashes[name]!=digest(run/name) for name in (full,light)):
            raise ValueError("Receipt digest mismatch")
        with np.load(run/full,allow_pickle=False) as z, np.load(run/light,allow_pickle=False) as a:
            keys = [k for k in a if k.startswith("actor/")]
            if len(keys)!=8:
                raise ValueError("Unexpected network or normalization keys")
            for k in keys:
                other = k
                if method=="ppo":
                    other = k.replace("actor/['obs_norm']","norm/").replace("actor/","params/")
                np.testing.assert_array_equal(z[other],a[k])
                if not np.isfinite(a[k]).all():
                    raise ValueError("Nonfinite actor")
            for scope,rate in counts.items():
                values = [int(z[k]) for k in z if k.startswith(scope+"/") and k.endswith(".count")]
                if not values or set(values)!={rate*u}:
                    raise ValueError((row["run"],scope,u,values))
            if u==0:
                initial={k:a[k] for k in keys}
                initial.update({k:z[k] for k in ("state/.index","state/.scene.q","state/.scene.v","key/")})
    return initial, dict(run=row["run"], receipt=row["receipt_sha256"], pairs=65,
                         optimizer_steps_per_update=counts)


def main():
    data=read(ROOT/"dense/family-summary.json")
    rows = []
    for task in ("arm","wheel"):
        for seed in (90,92,93):
            group = [r for r in data["rows"] if r["task"]==task and r["seed"]==seed]
            if sorted(r["method"] for r in group)!=sorted(METHODS):
                raise ValueError("Incomplete matched group")
            common = None
            for row in group:
                initial, check = audit(row)
                if common is None:
                    common = initial
                for k,v in common.items():
                    np.testing.assert_array_equal(v,initial[k])
                rows.append(check)
    out=dict(groups=6,runs=rows,actor_pairs=sum(r["pairs"] for r in rows),
             shared_initial_fields=sorted(common),script_sha256=digest(Path(__file__)))
    (ROOT/"dense/family-audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["groups"],"matched groups",out["actor_pairs"],"restored actor pairs")


if __name__=="__main__":
    main()
