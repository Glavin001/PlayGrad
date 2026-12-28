"""Export the six final EMAs, preserving upstream observation normalization."""
import argparse
from pathlib import Path
import numpy as np

from nablapo.policy.spec import flat_params
from playgrad.files import read, sha, write
from reference.transfer_random import fingerprint, restore
from scripts.official_nabla import package_check
from scripts.transfer_panel import ROOT, LARGE, check_lock, require


def export(dest):
    package_check("cheetah-run")
    for root in (ROOT, LARGE):
        for job, source in check_lock(root)["runs"].items():
            run = Path("reports/modal")/job/"bench"
            label = source["checkpoints"]["final"]
            spec, weights = restore(run, label)
            sampled = read(root/"procedural"/source["level"][0]/job/"final.json")
            require(fingerprint(weights) == sampled["weights"], "Restored arrays changed")
            out = dest/job
            out.mkdir(parents=True, exist_ok=False)
            with (out/"actor.npz").open("xb") as file:
                np.savez(file, **flat_params(weights))
            spec["provenance"].update(actor="ema", update=label["update"], job=job,
                                      checkpoint_sha256=label["sha256"],
                                      weights_sha256=sha(out/"actor.npz"),
                                      source_spec_sha256=source["policy"])
            write(out/"policy_spec.json", spec)
            tape = root/"episodes"/job/source["level"]/"final/native.npz"
            with np.load(tape,allow_pickle=False) as data:
                np.savez(out/"example.npz", observation=data["observations"][0],
                         command=data["actions"][0])
            print(job, label["update"], source["observation"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    export(ap.parse_args().dest)
