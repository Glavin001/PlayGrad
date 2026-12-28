"""Recreate native GPU pilot scorecards locally from receipt-bound actors only."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from playgrad.files import read, sha, write


def stage(source, destination):
    receipt=read(source/"receipt.json")
    reservation=read(source/"reservation.json")
    job,=reservation["plan"]["jobs"]
    if receipt["status"]!="completed" or receipt.get("protocol_violation"):
        raise ValueError("Only completed development trials can be rescored")
    if job["check"] not in {"native-ppo","native-nablapo","native-shac","family-train"}:
        raise ValueError("Expected a native h4 pilot or family training receipt")
    inputs=receipt["hashes"]
    if not {"task/ckpt/actor_000000.npz","evaluation.json","task/nabla_cuda.json"} <= set(inputs):
        raise ValueError("Missing GPU endpoint evidence")
    for part,expected in inputs.items():
        path=source/part
        if (Path(part).is_absolute() or ".." in Path(part).parts or path.is_symlink()
                or not path.resolve().is_relative_to(source.resolve()) or sha(path)!=expected):
            raise ValueError(f"Unverified GPU input {part}")
    destination.mkdir(parents=True,exist_ok=False)
    for part in ("receipt.json","reservation.json",*inputs):
        dst=destination/part
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(source/part,dst)
    return job,reservation["plan"]["files"]


def rescore(source, out):
    from scripts.phase2 import summarize
    job,files=stage(source,out)
    if job["check"]=="family-train":
        from scripts.families_pack import build
        from scripts.family_train import evaluate
        name,=job["levels"]
        if name not in read("locks/inventory.json")["kinetix"]:
            raise ValueError("Unexpected scene")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            build(root,root/"selected.json",name)
            package=root/name
            for part in ("manifest.json","case.json","model.xml","reference.json"):
                if sha(package/part) != files[f"runs/families/{name}/{part}"]:
                    raise ValueError(f"Scene differs from original submission in {part}")
            run=out/"task"
            evaluate(package,read(run/"training.json")["seed"],run,"mujoco_cpu")
            subprocess.run(["bash","scripts/family_original.sh",package,run],check=True)
    else:
        subprocess.run(["bash","scripts/native-score.sh",out],check=True)
    result=summarize(out,{})
    scores={runtime:{phase:result[runtime][phase]["successes"] for phase in ("initial","trained")}
            for runtime in ("nabla_cuda","mujoco_cpu","native")}
    write(out/"rescored.json",dict(receipt_sha256=sha(out/"receipt.json"),wins=scores,
                                   native="kinetix_jax2d",device_reused=True))
    print(scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    rescore(args.source,args.out)
