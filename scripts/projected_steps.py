"""Measure native score changes along saved NablaEngine directional derivatives."""
import argparse
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from playgrad.windows import HORIZONS

SOURCE = Path("reports/modal/windows-001/levels")
LEVELS = ("s/h4_thrust_aim","s/h2_one_wheel_car","m/arm_left")
RADIUS = .01
ZERO = 1.e-7
METHODS = ("ascent","random","opposite")


def inputs(name):
    path=SOURCE/name
    evidence=read(path/"windows.json")
    if (evidence["backend"]!="nabla_cuda" or evidence["level"]!=name or evidence["warnings"]
            or evidence["arrays_sha256"]!=sha(path/"references.npz")
            or evidence["manifest"]!=read("reports/families.json")["levels"][name]["manifest_sha256"]):
        raise ValueError("Missing or mismatched GPU evidence")
    with np.load(path/"references.npz",allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def commands(data):
    # The saved directions are independent symmetric signs before observing AD.
    # Reuse the same two displacements for all three policies. Only prefixes
    # contribute, so commands after each measured horizon remain unchanged.
    start = data["command"].transpose(1,0,2)
    arms = [start]
    for h in HORIZONS:
        delta = np.zeros_like(start)
        delta[:,:h] = data["direction"][:h].transpose(1,0,2) * np.float32(RADIUS/np.sqrt(h))
        arms.extend((start+delta,start-delta))
    x = np.stack(arms)
    if not (np.isfinite(x).all() and (abs(x[...,:4])<1).all() and ((x[...,4:]>0)&(x[...,4:]<1)).all()):
        raise ValueError("Expected interior actions")
    return x


def replay(name, x, original):
    if original:
        from reference.kinetix_matrix_long import runner,load_from_json_file
        initial,fixed,params=load_from_json_file(name)
        def score(part):
            done,win,rewards,_=runner(fixed)(initial,part,params)
            return np.asarray(rewards),np.asarray(win)
    else:
        from playgrad.levels import Level
        from scripts.kinetix_matrix_port import batch
        level=Level(name)
        assert not level.score_pairs
        def score(part):
            steps,event,_,reward=batch(level,part)
            wins = np.zeros(reward.shape,bool)
            wins[np.arange(len(part)),steps-1]=event==1
            return reward,wins
    parts=x.reshape(-1,*x.shape[-2:])
    if len(parts)%100:
        raise ValueError("Missing binding directions")
    values=[score(chunk) for chunk in np.split(parts,len(parts)//100)]
    result=[np.concatenate(v).reshape(x.shape[:-1]) for v in zip(*values,strict=True)]
    if not np.isfinite(result[0]).all():
        raise ValueError("Nonfinite scores")
    return dict(rewards=result[0], wins=result[1])


def contrasts(positive,negative,slope):
    # Only the signed projection is available, not the full action gradient.
    # No movement when the projection is zero. The random arm uses +v.
    if not np.isfinite(slope).all():
        raise ValueError("Nonfinite adjoint")
    def choose(g):
        return np.where(g>ZERO,positive,np.where(g< -ZERO,negative,0.))
    return dict(ascent=choose(slope),random=positive,opposite=choose(-slope))


def stats(delta):
    return dict(up=int((delta>ZERO).sum()),down=int((delta< -ZERO).sum()),
                flat=int((abs(delta)<=ZERO).sum()),mean=float(delta.mean()))


def summarize(data, rewards, wins):
    n=len(data["bindings"])
    assert rewards.shape==wins.shape==(9,n,16)
    scores=np.cumsum(rewards,axis=-1,dtype=np.float64)
    groups={}
    for i,h in enumerate(HORIZONS):
        key=f"native_score_{h}"
        slope=data[key+"_ad"]
        changed=data[f"switch_{h}"][0]
        center=scores[0,:,h-1]
        plus,minus=scores[1+2*i:3+2*i,:,h-1]-center
        moves=contrasts(plus,minus,slope)
        for b in np.unique(data["bindings"]):
            sel=data["bindings"]==b
            assert sel.sum()==100
            groups[f"{b}/{h}"]=dict(binding=int(b),horizon=h,samples=int(sel.sum()),
                gpu_switches=int(changed[sel].sum()),gpu_zero=int((abs(slope[sel])<=ZERO).sum()),
                center_wins=int(wins[0,sel,:h].sum()),
                perturbed_wins=int(wins[1+2*i:3+2*i,sel,:h].sum()),
                moves={k:stats(d[sel]) for k,d in moves.items()})
    return groups


def aggregate(root):
    out={}
    for name in LEVELS:
        data=inputs(name)
        row=out[name]=dict(source_sha256=sha(SOURCE/name/"references.npz"))
        for backend in ("original","port"):
            path=root/backend/(name+".npz")
            with np.load(path,allow_pickle=False) as actual:
                row[backend]=dict(sha256=sha(path),records=summarize(data,**actual))
    return dict(levels=out,radius=RADIUS,zero=ZERO,horizons=list(HORIZONS))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("original","port","report"))
    p.add_argument("out",type=Path)
    args=p.parse_args()
    if args.mode=="report":
        write(args.out/"summary.json",aggregate(args.out))
    else:
        for name in LEVELS:
            dst=args.out/args.mode/(name+".npz")
            if dst.exists():
                raise FileExistsError(dst)
            dst.parent.mkdir(parents=True,exist_ok=True)
            x=commands(inputs(name))
            np.savez_compressed(dst,**replay(name,x,args.mode=="original"))
            print(name,args.mode,x.shape,flush=True)
