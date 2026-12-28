"""Stream the production generator through the CPU port and preserve all failures."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from playgrad.files import read, sha, write
from playgrad.levels import Level
from playgrad.physics import load
from playgrad.procedural.coverage import compare, describe, raw
from playgrad.procedural.partition import Ownership, fingerprint, seed_for

ROOT = Path("runs/procedural-sweep")
OUT = Path("reports/procedural-sweep")
ACTION = [.5] * 6


def totals():
    return dict(attempted=0, valid=0, rejected=0, compiled=0, executed=0, failed=0,
                outcomes=Counter(), contacts=0, changed=0)




def generator(size, args, original):
    path = ROOT / f"{size}-original.jsonl"
    command = [".venv-kinetix/bin/python", "scripts/procedural_draws.py", size,
               "--count", str(args.count), "--bank", str(args.bank),
               "--mutations", str(args.mutations), "--paired", str(args.paired)]
    env = dict(os.environ, PYTHONPATH="/work", JAX_PLATFORMS="cpu")
    if original:
        if not args.reuse_original:
            env["PYTHONPATH"] += ":/work/upstream/Kinetix"
            with path.open("w") as file:
                subprocess.run([*command, "--original"], stdout=file, env=env, check=True)
        with path.open() as file:
            yield from map(json.loads, file)
    else:
        with subprocess.Popen(command, text=True, stdout=subprocess.PIPE, env=env) as proc:
            yield from map(json.loads, proc.stdout)
        if proc.returncode:
            raise RuntimeError(f"Production worker returned {proc.returncode}")


def sweep(size, args, ownership, named, mutation_keys):
    reference = {}
    native = []
    errors = []
    for row in generator(size, args, True):
        if "error" in row:
            errors.append(dict(row, stage="original"))
        elif row["split"] == "oracle":
            native.append(row["features"])
        else:
            reference[row["seed"], tuple(row["operations"])] = row["hash"]
    stats = {key: totals() for key in ("train", "dev", "heldout", "mutations")}
    exact = Counter()
    features = []
    signatures = {key: sha256() for key in stats}
    sequences = Counter()
    mutated = set()
    previous = None
    named_matches = []
    paired = ROOT / f"{size}-heldout.jsonl"
    with paired.open("w") as file:
        for row in generator(size, args, False):
            scene = row.pop("scene", None)
            split, index, seed, ops = (row[k] for k in ("split", "index", "seed", "operations"))
            assert seed == seed_for(size, split, index)
            bucket = "mutations" if ops else split
            counts = stats[bucket]
            counts["attempted"] += 1
            stage = "generate"
            try:
                if scene is None:
                    raise ValueError(row["error"])
                counts["valid"] += 1
                stage = "fingerprint"
                if ops:
                    sequences["+".join(ops)] += 1
                    key = fingerprint(scene)
                    assert seed == previous[0]
                    counts["changed"] += int(previous[1] != key)
                    mutated.add(key)
                    mutation_keys[key] = dict(size=size, index=index, seed=seed)
                else:
                    key = ownership.check(size, split, index, scene)
                    previous = seed, key
                signatures[bucket].update(bytes.fromhex(key))
                if key in named:
                    named_matches.append(dict(row, level=named[key]))
                if split == "heldout" and not ops:
                    features.append(describe(scene))
                    if index < args.paired:
                        file.write(json.dumps(dict(row, scene=scene), separators=(",", ":")) + "\n")
                if split == "heldout" and index < max(args.paired, args.mutations):
                    stage = "exact"
                    expected = reference.pop((seed, tuple(ops)), None)
                    actual = raw(scene)
                    if expected != actual:
                        errors.append(dict(row, stage=stage, expected=expected, actual=actual))
                    else:
                        exact[bucket] += 1
                stage = "compile"
                level = Level(f"{size}-{seed}", scene=scene)
                counts["compiled"] += 1
                stage = "execute"
                state = level.step(level.reset(), ACTION)
                if (not math.isfinite(state["reward"]) or
                        not np.isfinite(state["q"] + state["v"] + state["warm"]).all()):
                    raise FloatingPointError("non-finite first decision")
                counts["executed"] += 1
                counts["contacts"] += bool(state["contacts"])
                counts["outcomes"][state["event"]] += 1
            except Exception as exc:
                counts["failed"] += 1
                errors.append(dict(row, stage=stage, error=repr(exc)))
            if counts["attempted"] % 1000 == 0:
                print(size, bucket, counts["attempted"], "errors", len(errors), flush=True)
    if len(native) != args.count or reference:
        errors.append(dict(stage="original_count", independent=len(native), leftover=len(reference)))
    if len(features) != args.count:
        errors.append(dict(stage="production_count", independent=len(features)))
    for split, expected in (("train", args.bank), ("dev", args.bank),
                            ("heldout", args.count), ("mutations", args.mutations)):
        if stats[split]["attempted"] != expected:
            errors.append(dict(stage="count", split=split, expected=expected))
    result = dict(size=size, summary=stats, physical_hashes={k: h.hexdigest() for k, h in signatures.items()},
                  exact_against_original=exact, independent_original=len(native),
                  sequences=sequences, distinct_mutations=len(mutated), named_matches=named_matches,
                  features=compare(features, native), errors=errors)
    write(OUT / f"{size}.json", result)
    print(size, stats, exact, "errors", len(errors))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="sml")
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--bank", type=int, default=1000)
    parser.add_argument("--mutations", type=int, default=1000)
    parser.add_argument("--paired", type=int, default=128)
    parser.add_argument("--reuse-original", action="store_true")
    args = parser.parse_args()
    if not 0 < min(args.paired, args.mutations, args.bank) or args.count < max(args.paired, args.mutations):
        parser.error("count must cover both paired and mutation panels")
    ROOT.mkdir(exist_ok=True, parents=True)
    ownership = Ownership()
    named = {fingerprint(load(name)): name for name in read("locks/inventory.json")["kinetix"]}
    mutation_keys = {}
    runs = [sweep(size, args, ownership, named, mutation_keys) for size in args.sizes]
    leaks = [dict(reset=ownership.scenes[k], mutation=mutation_keys[k])
             for k in sorted(set(ownership.scenes) & set(mutation_keys))
             if ownership.scenes[k]["split"] != "heldout"]
    passed = not leaks and not ownership.collisions and all(
        not r["errors"] and not r["named_matches"] for r in runs)
    report = dict(backend="mujoco_cpu", mujoco=mujoco.__version__, cuda=False, decisions=1,
                  action=ACTION, config={k: v for k, v in vars(args).items() if k != "reuse_original"},
                  blind_reserved=True, filter="off", sizes=args.sizes, simulator=sha("playgrad/levels.py"),
                  lock=sha("locks/sources.txt"), generation=sha("playgrad/procedural/worker.py"),
                  distinct_reset_seeds=len(ownership.seeds), distinct_reset_scenes=len(ownership.scenes),
                  collisions=ownership.collisions, mutation_leaks=leaks, checked_named=len(named),
                  structural_and_execution_passed=passed,
                  feature_distribution_passed=all(r["features"]["passed"] for r in runs))
    write(OUT / "summary.json", report)
    print(report)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
