"""Export actor-only copies of the nine locked H4 policies for the private inspector."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from playgrad.files import sha, write
from playgrad.inference import load
from reference.h4_dense import batch_actor, weights
from scripts.h4_select import verify


def export(row, root):
    source = Path(row["checkpoint"])
    method, seed, u = row["method"], row["seed"], row["update"]
    if sha(source) != row["checkpoint_sha256"]:
        raise ValueError("Selected policy changed")
    run = root/f"{method}-{seed}"
    (run/"ckpt").mkdir(parents=True, exist_ok=True)
    dest = run/f"ckpt/actor_{u:06d}.npz"
    spec = run/"policy_spec.json"
    shutil.copyfile(source.parent.parent/spec.name, spec)
    if sha(spec) != row["policy_spec_sha256"]:
        raise ValueError("Selected network changed")
    with np.load(source, allow_pickle=False) as z:
        data = {k:z[k] for k in z if k.startswith("actor/") or k=="__meta__"}
    np.savez_compressed(dest, **data)
    original = weights(source,u)
    for a,b in zip(original,weights(dest,u),strict=True):
        np.testing.assert_array_equal(a,b)
    x = np.array([[1,0,0,0],[.8,-.2,.5,-1],[1.5,-1,0,.1]],np.float32)
    estimates = [load(run,u,raw=True)(v)[0] for v in x]
    np.testing.assert_allclose(estimates,batch_actor([original])(x[None])[0],atol=1e-6)
    keys = ("method","seed","update","wins","checkpoint_sha256","policy_spec_sha256")
    return dict(**{k:row[k] for k in keys},actor_sha256=sha(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock_sha256")
    root = Path("reports/dense/play")
    rows = [export(r,root) for r in verify(parser.parse_args().lock_sha256)]
    write(root/"actors.json",rows)
