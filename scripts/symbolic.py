"""Check all symbolic modes against independently recorded original Kinetix fields."""
from pathlib import Path
import numpy as np
from playgrad.files import read,write,sha
from playgrad.levels import Level
from playgrad.observations import make_observer,observe_state,initial_contacts


def compare(name,reference):
    level=Level(name)
    observed=observe_state(make_observer(level,"all"),level.reset(),initial_contacts(level))
    rows={}
    for field,value in observed.items():
        key=name+"/"+field
        expected=reference[key]
        arr=np.asarray(value)
        if expected.shape!=arr.shape:
            raise ValueError(f"Wrong shape {field} {expected.shape} {arr.shape}")
        error=np.abs(expected.astype(float)-arr.astype(float))
        rows[field]=dict(shape=arr.shape,dtype=str(arr.dtype),max_abs=float(np.max(error,initial=0.)),
                         passed=bool(arr.dtype==expected.dtype and np.all(error<=1.e-5)))
    return dict(fields=rows,passed=all(r["passed"] for r in rows.values()) and len(rows)==13)


def replay_device(root=Path("reports"), folder="gpu-scoring"):
    import jax
    score=read(root/folder/"score.json")
    report={}
    for name,meta in score["levels"].items():
        path=root/"modal"/score["run"]/"levels"/name/"decisions.npz"
        native=root/folder/(name+".npz")
        if sha(path)!=meta["source_sha256"] or sha(native)!=meta["replay_sha256"]:
            raise ValueError("Unverified recorded pose or observation")
        level=Level(name)
        observe=jax.jit(jax.vmap(make_observer(level)))
        with np.load(path,allow_pickle=False) as data, np.load(native,allow_pickle=False) as original:
            width=len(data["step"])
            errors={}
            for prefix,poses,mask in (("input_obs_",data["before"],data["previous"]),
                                      ("obs_",data["poses"][:,-1],data["active_pairs"][:,-1])):
                moving=poses[:,list(level.slots)]
                q=moving[:,:,:3].reshape(width,-1)
                v=moving[:,:,3:].reshape(width,-1)
                result=jax.device_get(observe(q,v,mask))
                for field,value in result._asdict().items():
                    key=prefix+field
                    expected=original[key]
                    np.testing.assert_allclose(value,expected,atol=1.e-5,rtol=0.,equal_nan=False)
                    errors[key]=float(np.abs(value.astype(float)-expected.astype(float)).max(initial=0.))
            report[name]=dict(decisions=width,max_absolute_errors=errors)
    return report


def main():
    path=Path("reports/symbolic-reset.npz")
    rows={}
    with np.load(path,allow_pickle=False) as arrays:
        for name in read("locks/inventory.json")["kinetix"]:
            try:
                rows[name]=compare(name,arrays)
            except Exception as exc:
                rows[name]=dict(passed=False,error=str(exc))
            if not rows[name]["passed"]:
                print(name,rows[name].get("error"), [k for k,v in rows[name].get("fields",{}).items() if not v["passed"]],flush=True)
    passed=sum(x["passed"] for x in rows.values())
    write("reports/symbolic.json",dict(levels=rows,device_tape=replay_device(),reference_sha256=sha(path),passed=passed,
                                     features_sha256=sha("playgrad/_kinetix_features.py")))
    print(passed,len(rows))
    if passed!=len(rows):
        raise SystemExit(1)


if __name__=="__main__":
    main()
