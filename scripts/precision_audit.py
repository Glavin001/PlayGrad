"""Compare frozen action gradients using identical physical states, noise and branch signatures."""
from pathlib import Path
import argparse
import numpy as np
from scripts.critic_direction import stability
from playgrad.files import read,sha,write


SOURCE = Path("reports/modal/critic-replay-001")


def load(file):
    record = read(file.with_suffix(".json"))
    if sha(file)!=record["trace_sha256"]:
        raise ValueError(file)
    with np.load(file) as data:
        return dict(data)


def comparison(u, folder):
    path = f"direction_{u:06d}.npz"
    ref = load(SOURCE/"directions"/path)
    variants = dict(training=ref,critic=load(folder/"critic"/path),both=load(folder/"both"/path))
    rows = {}
    keep = ref["mask"].copy()
    for mode,data in variants.items():
        for key in ("checkpoint_sha256","start","state_q","state_v","state_warm","reset"):
            np.testing.assert_array_equal(data[key],ref[key])
        # JAX inverse-normal evaluation can differ by a few ulps between Linux ARM and CUDA.
        err = float(np.max(abs(data["noise"]-ref["noise"])))
        if "ad" in data:
            np.testing.assert_array_equal(data["noise"],ref["noise"])
        else:
            np.testing.assert_allclose(data["noise"],ref["noise"],rtol=5e-7,atol=1e-7)
        fd, stable, _ = stability(data)
        same = np.all(data["signature"]==ref["signature"],axis=(0,2))
        reliable = data["mask"] & same[None,:] & ref["mask"] & stable[2]
        keep &= reliable
        rows[mode]=dict(fd=fd[2],g=data.get("ad",ref["ad"])[2],live=reliable,
                        matching_lanes=int(same.sum()),noise_error=err,backend=str(data["method"]))
    result = {}
    for mode,x in rows.items():
        fd, g = x["fd"],x["g"]
        def numbers(mask):
            err = np.abs(fd-g)
            return dict(n=int(mask.sum()),passed=int(np.sum(mask & (err<=.001+.05*abs(fd)))),
                        p95=float(np.quantile(err[mask],.95)) if mask.any() else None)
        result[mode]=dict(backend=x["backend"],matching_lanes=x["matching_lanes"],noise_error=x["noise_error"],
                          stable=numbers(x["live"]),common=numbers(keep))
    return result


def report(source,out,updates):
    rows = {str(u):comparison(u,source) for u in updates}
    totals = {}
    for k in ("training","critic","both"):
        totals[k] = dict(backend=rows[str(updates[0])][k]["backend"])
        for mask in ("stable","common"):
            totals[k][mask]={key:sum(row[k][mask][key] for row in rows.values()) for key in ("n","passed")}
        totals[k]["matching_lanes"]=sum(row[k]["matching_lanes"] for row in rows.values())
        totals[k]["max_noise_error"]=max(row[k]["noise_error"] for row in rows.values())
    print(totals)
    write(out,dict(totals=totals,results=rows,levels=["s/h4_thrust_aim"],
        comparison="Centered FD vs same-mode raw CUDA adjoint. MuJoCo CPU FD uses original CUDA adjoint. "
                   "Only active interior entries with matching baseline signatures and two stable scales. "
                   "Common uses the intersection across modes."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    report(args.source,args.out,read(SOURCE/"task/gradients.json")["direction_updates"])
