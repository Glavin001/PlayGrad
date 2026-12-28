"""Recheck only affected procedural cases against previous immutable action tapes."""
import argparse
import json
from pathlib import Path
import numpy as np

from playgrad.files import sha,write
from playgrad.levels import Level
from playgrad.procedural.coverage import raw
from scripts.procedural_controls import CONTROLS,policies


def inspect(root,size):
    cases=[]
    path=Path(f"reports/overlap-baseline/{size}-scores.npz")
    with np.load(path,allow_pickle=False) as data:
        records=dict(data)
    with (root/f"{size}-heldout.jsonl").open() as f:
        for index,row in enumerate(map(json.loads,f)):
            if index>=len(records["port_hashes"]):
                break
            if raw(row["scene"])!=records["port_hashes"][index]:
                raise ValueError("Unexpected scene")
            level=Level(str(row["seed"]),scene=row["scene"])
            if not level.score_pairs:
                continue
            for j,controls in enumerate(policies(size,index)):
                state=level.reset()
                for cmd in controls:
                    state=level.step(state,cmd)
                    if state["terminated"] or state["truncated"]:
                        break
                i=index,j
                before=int(records["port_events"][i])
                after=state["event"]
                expected=int(records["heldout_events"][i])
                prev=int(records["port_steps"][i])
                cases.append(dict(index=index,seed=row["seed"],pairs=level.score_pairs,policy=CONTROLS[j],
                                  before=before,after=after,original=expected,before_steps=prev,
                                  after_steps=state["step"],original_steps=int(records["heldout_steps"][i]),
                                  original_score=float(records["heldout_rewards"][i].sum()),
                                  after_score=state["score"],before_score=float(records["port_rewards"][i].sum())))
    return dict(archive_sha256=sha(path),cases=cases,layouts=len(cases)//len(CONTROLS),
                changed=sum((r["before"],r["before_steps"])!=(r["after"],r["after_steps"]) for r in cases),
                before_match=sum(r["before"]==r["original"] for r in cases),
                after_match=sum(r["after"]==r["original"] for r in cases))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/procedural-sweep"))
    args=parser.parse_args()
    rows={}
    for size in "sml":
        row=rows[size]=inspect(args.root,size)
        print(size,{k:v for k,v in row.items() if k!="cases"},flush=True)
    write("reports/overlap-replay.json",rows)
