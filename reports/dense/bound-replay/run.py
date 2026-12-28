"""Paired closed-loop outcomes from frozen regression interventions, on training resets only."""
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from playgrad.files import read, sha, write

ROOT = Path("reports/dense/bound-replay")
INTERVENTION = ROOT.parent/"saturation"
NAMES = ("baseline","remove_bound")


def prepare():
    from reports.dense.saturation.check import CASES, compare, jax_setup, variants
    jax_setup()
    obs = variants()[2]
    inputs = read(INTERVENTION/"result.json")
    if sha(INTERVENTION/"check.py") != inputs["script"]:
        raise ValueError("Unverified intervention code")
    files = []
    for (label,u), source in zip(CASES,inputs["rows"],strict=True):
        out = ROOT/f"{label}-{u}.npz"
        def save(baseline, changed, post):
            parts = {}
            for key,p in zip(NAMES,(baseline,changed),strict=True):
                arrays = [*post[:2], *(v for layer in p["net"] for v in layer)]
                if len(arrays)!=8 or not all(np.isfinite(v).all() for v in arrays):
                    raise ValueError("Invalid actor")
                parts.update({f"{key}_{i}":v for i,v in enumerate(arrays)})
            np.savez_compressed(out,**parts)
        row = compare(label,u,obs,save=save)
        if row["inputs"]!=source["inputs"] or row["order_sha256"]!=source["order_sha256"]:
            raise ValueError("Unmatched regression replay")
        files.append(dict(label=label,update=u,actors=out.name,sha256=sha(out)))
    write(ROOT/"actors.json",files)
    subprocess.run([".venv-kinetix/bin/python",__file__,"--native"],check=True,timeout=300,
                   env={**os.environ,"PYTHONPATH":"/work:/work/upstream/Kinetix"})


def score():
    from reference import h4_dense as h4
    resets = np.float32([r["reset"]["q"] for r in read("fixtures/variants.json")])
    gaps = resets[:,0]-resets[:,6]
    np.testing.assert_array_equal(resets[:,0]-gaps,resets[:,6])
    assert len(gaps)==100
    rows = []
    # Match the training pool's exact float32 positions. Exclude all selection
    # and validation cases. Repeat with swapped lane groups to check batch effects.
    with patch.multiple(h4,GAPS=gaps,WIDTH=208,LANES=np.arange(200)):
        rollout=h4.simulator()
        for run in read(ROOT/"actors.json"):
            path=ROOT/run["actors"]
            if sha(path)!=run["sha256"]:
                raise ValueError("Actor file changed")
            with np.load(path,allow_pickle=False) as z:
                actors=[[z[f"{name}_{i}"] for i in range(8)] for name in NAMES]
            first=rollout(actors)
            reverse=rollout(actors[::-1])[::-1]
            if first!=reverse:
                raise ValueError("Lane swap changed a trajectory")
            a,b=map(h4.summarize,first)
            pairs=list(zip(*first,strict=True))
            gained=[i for i,(x,y) in enumerate(pairs) if y["success"] and not x["success"]]
            lost=[i for i,(x,y) in enumerate(pairs) if x["success"] and not y["success"]]
            rows.append(dict(**run,baseline=a,remove_bound=b,gained=gained,lost=lost))
            print(run["label"],[(r["successes"],r["hazards"],r["average_score"]) for r in (a,b)])
    write(ROOT/"scores.json",dict(rows=rows,swapped_equal=True,hashes={str(p):sha(p) for p in
          (Path("fixtures/variants.json"),Path("reference/h4_dense.py"),Path("locks/sources.txt"),
           INTERVENTION/"result.json",ROOT/"actors.json",ROOT/"run.py")}))


if __name__=="__main__":
    score() if "--native" in sys.argv else prepare()
