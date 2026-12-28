"""Replay exact GPU physics tapes using the isolated upstream Kinetix runtime."""
import argparse
import os
from pathlib import Path
import subprocess
import numpy as np

from playgrad.levels import Level
from playgrad.device_trace import verify
from playgrad.files import read,sha,write


def main(run,output):
    receipt=read(run/"receipt.json")
    if receipt["status"]!="completed" or receipt["protocol_violation"]:
        raise ValueError("Incomplete or out-of-budget run")
    plan=read(run/"reservation.json")["plan"]
    results={}
    inputs={}
    args=[".venv-kinetix/bin/python","reference/kinetix_tape.py"]
    for name in plan["levels"]:
        path=run/"levels"/name/"decisions.npz"
        digest=sha(path)
        if digest!=receipt["hashes"][str(path.relative_to(run))]:
            raise ValueError("Unverified physics tape")
        target=output/(name+".npz")
        if inputs:
            args.append("--also")
        args.extend((path, target))
        inputs[name]=(path,target,digest)
    subprocess.run(args,env=dict(os.environ,PYTHONPATH="/work:/work/upstream/Kinetix"),
                   check=True,timeout=120*len(inputs))
    for name,(path,target,digest) in inputs.items():
        with np.load(path,allow_pickle=False) as tape, np.load(target,allow_pickle=False) as replay:
            if str(tape["name"])!=name or str(tape["backend"])!="nabla_cuda":
                raise ValueError("Tape identity mismatch")
            row=verify(tape,replay,max_timesteps=Level(name).params['max_timesteps'])
            row.update(source_sha256=digest,replay_sha256=sha(target),
                       contact_decisions=int(tape["active_pairs"].any((1,2,3)).sum()))
        results[name]=row
        write(output/"score.json",dict(run=run.name,levels=results))
        print(name,row,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--observations",action="store_true",
                        help="Also compare every input and output entity field against the independent replay")
    args=parser.parse_args()
    main(args.run,args.output)
    if args.observations:
        from scripts.symbolic import replay_device
        levels=replay_device(folder=args.output.resolve())
        write(args.output/"observations.json",dict(score_sha256=sha(args.output/"score.json"),levels=levels))
