"""Offline validation only. Stage local bundles in temporary storage, then discard them."""

import argparse
from collections import Counter
from pathlib import Path
import tempfile
from types import SimpleNamespace

from playgrad import handoff
from playgrad.families import unpack
from playgrad.files import read, sha, write
from playgrad.qualification import groups
from scripts.modal_run import verified_inputs, verify

CACHE = Path("runs/cache-families")
CHECKS = ("family-train", "family-probe", "family-windows")


def cases(models):
    for name in sorted(models):
        yield "family-train", [name]
    for check in CHECKS[1:]:
        for batch in groups(models, 4):
            yield check, list(batch)


def check_case(root, check, levels, builds):
    if check not in CHECKS or not 1 <= len(levels) <= 4:
        raise ValueError("Unrecognized diagnostic or layout count")
    folder = root / "bundle"
    handoff.bundle(folder, levels, family_training=check=="family-train", family_windows=check=="family-windows")
    path = root / "plan.json"
    args = SimpleNamespace(bundle=folder, check=check, backend="modal", gpu="L4", engine="candidate",
                           max_run_seconds=600, max_gpu_seconds=600, out=path)
    handoff.plan(args)
    plan = read(path)
    job = verify(folder, plan)
    if job["check"] != check or job["levels"] != levels or not plan["dry_run"]:
        raise ValueError("Plan changed after staging")
    libs = verified_inputs(folder, CACHE, job)
    hashes = {p.name:sha(p) for p in libs}
    for name in levels:
        package = folder / "runs/families" / name
        level, _, _, model = unpack(package)
        build = builds[name]
        if not model["active"] or not level.goal_pairs or level.level_id != name:
            raise ValueError(f"Unusable training model {name}")
        if not build["complete"] or build["manifest_sha256"] != sha(package / "manifest.json"):
            raise ValueError(f"No verified build for {name}")
        if hashes[f"libdk_g1_sm_89_{build['key']}.so"] != build["sha256"]:
            raise ValueError(f"Compiled artifact changed for {name}")
    return dict(check=check, levels=levels, plan_sha256=sha(path), bundle_sha256=sha(folder/"bundle.json"),
                libraries=hashes, byte_count=sum(p.stat().st_size for p in libs))


def audit(path):
    catalog=read("reports/families.json")["levels"]
    builds=read("reports/compiled-models.json")["levels"]
    verified=read("reports/phase1.json")["source_sha256"]
    if set(catalog)!=set(read("locks/inventory.json")["kinetix"]) or set(builds)!=set(catalog):
        raise ValueError("Catalog no longer matches the suite")
    if verified != handoff.tree_hash():
        raise ValueError("Reverify the source tree before validating bundles")
    rows, errors = [], []
    for check, levels in cases(catalog):
        try:
            with tempfile.TemporaryDirectory() as temp:
                rows.append(check_case(Path(temp), check, levels, builds))
        except Exception as exc:
            errors.append(dict(check=check,levels=levels,error=repr(exc)))
            print(errors[-1],flush=True)
    if verified != handoff.tree_hash():
        raise ValueError("Source changed during validation")
    result = dict(dry_run=True, gpu_calls=0, source_sha256=verified, revision=handoff.revision(),
                  compiled_sha256=sha("reports/compiled-models.json"), cases=rows, errors=errors,
                  counts={k:sum(len(row["levels"]) for row in rows if row["check"]==k) for k in CHECKS})
    write(path,result)
    print(result["counts"],"errors",len(errors))
    for check in CHECKS:
        tested=Counter(name for row in rows if row["check"]==check for name in row["levels"])
        if tested != Counter(catalog.keys()):
            raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    audit(parser.parse_args().out)
