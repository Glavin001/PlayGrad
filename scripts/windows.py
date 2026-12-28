"""Validate fixed physical action windows on CPU before the separate device probe."""
import argparse
from pathlib import Path

import numpy as np
from playgrad.families import unpack
from playgrad.files import sha,write
from playgrad.windows import controls, references, run, HORIZONS, SCALES, OBJECTIVES


def local(level,case,n):
    command,direction,bindings,components=controls(case,n)
    # Use Level.step for actual local physical finite differences. The CPU
    # port has no adjoint, so this panel only tests the numerical references.
    def measure(seq):
        values=[]
        modes=[]
        for i,component in enumerate(components):
            state=level.reset()
            path=[]
            def contacts(_,__,pairs):
                path.append(tuple(sorted(pairs)))
            for action in seq[:,i]:
                state=level.step(state,action,on_substep=contacts)
                path.append(state["event"])
                if state["terminated"] or state["truncated"]:
                    break
            values.append((state["v"][component],state["score"]))
            modes.append(path)
        return np.array(values).T,modes
    data={}
    for horizon in HORIZONS:
        x=command[:horizon]
        c,signature=measure(x)
        d=direction[:horizon]/np.sqrt(np.float32(horizon))
        plus,minus,changed=[],[],[]
        for scale in SCALES:
            hi,a=measure(x+scale*d)
            lo,b=measure(x-scale*d)
            changed.append([hi!=mid or lo!=mid for hi,lo,mid in zip(a,b,signature,strict=True)])
            plus.append(hi)
            minus.append(lo)
        for i,what in enumerate(OBJECTIVES):
            key=f"{what}_{horizon}"
            index,fd=references(c[i],np.array(plus)[:,i],np.array(minus)[:,i],np.array(changed))
            data[key]={}
            for channel in np.unique(bindings):
                mask=bindings==channel
                stable=mask & (index>=0)
                selected=fd[index[stable],np.where(stable)[0]]
                data[key][str(channel)]=dict(samples=int(mask.sum()),stable=int(stable.sum()),
                         significant=int((abs(selected)>.01).sum()),nonzero=int((abs(selected)>1.e-7).sum()),
                         switches=int(np.asarray(changed)[:,mask].any(axis=0).sum()))
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package",type=Path)
    parser.add_argument("--cuda",action="store_true")
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    level,case,_,_=unpack(args.package)
    args.out.mkdir(parents=True,exist_ok=True)
    report=dict(level=level.level_id,manifest=sha(args.package/"manifest.json"),
                seed=53421,scales=SCALES,n=100,horizons=HORIZONS,backend="mujoco_cpu")
    if args.cuda:
        from nablaengine import jax_ffi
        from playgrad.engine import Engine
        engine=Engine(level.model,level.scene,case["reset"])
        jax_ffi.read_diagnostics(reset=True)
        data,arrays=run(engine,case)
        path=args.out/"references.npz"
        np.savez_compressed(path,**arrays)
        diagnostics=jax_ffi.read_diagnostics(reset=True)
        warnings={k:v for k,v in diagnostics.items() if v and any(w in k for w in
            ("nonfinite","mismatch","overflow","unsupported","singular","nonconv","iteration_limit"))}
        report.update(backend=engine.backend,windows=data,diagnostics=diagnostics,warnings=warnings,
                      cache_hit=not engine.info["built"],arrays_sha256=sha(path))
    else:
        report["finite_differences"]=local(level,case,100)
    write(args.out/"windows.json",report)
    print(level.level_id,report["backend"],flush=True)


if __name__=="__main__":
    main()
