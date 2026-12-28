"""CPU Kinetix check of nine locked actors. Preflight never generates new starts."""
import argparse
from itertools import combinations
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np

from playgrad.files import read, sha
from playgrad.inference import load
from reference import h4_curve
from reference.h4_dense import GAPS
from scripts.h4_select import COUNT, EXTRA_SEED, METHODS, ROOT, SEEDS, publish, select, verify


def extra_starts(rng):
    """Draw in stream order, testing collisions in the native float32 coordinate."""
    q = np.float32(read("fixtures/h4-reset.json")["q"])
    known = h4_curve.panels(float(q[0]-q[6]))
    used = set(q[0]-np.float32(known))
    used.add(q[6])
    used.update(np.float32(v["reset"]["q"][6]) for v in read("fixtures/variants.json"))
    gaps = []
    skipped = 0
    while len(gaps) < COUNT:
        gap = float(rng.uniform(.55, 1.55))
        x = q[0]-np.float32(gap)
        if x in used:
            skipped += 1
        else:
            used.add(x)
            gaps.append(gap)
    return np.array(gaps), skipped


def actor(pick):
    """Reuse the exported NumPy inference code even for intermediate full files."""
    checkpoint = Path(pick["checkpoint"])
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/"ckpt").mkdir()
        dst = path/f'ckpt/actor_{pick["update"]:06d}.npz'
        shutil.copyfile(checkpoint, dst)
        shutil.copyfile(checkpoint.parent.parent/"policy_spec.json", path/"policy_spec.json")
        if sha(dst) != pick["checkpoint_sha256"] or sha(path/"policy_spec.json") != pick["policy_spec_sha256"]:
            raise ValueError("Actor changed after selection")
        return load(path, pick["update"])


def evaluate(picks, gaps):
    # The original simulator takes the gap panel at construction. Keep its
    # canonical/grid prefix, then report only the requested extra starts.
    native = h4_curve.panels
    def panel(canonical):
        return np.r_[native(canonical)[:h4_curve.DEVELOPMENT], gaps]

    with patch.object(h4_curve, "panels", panel):
        rollout = h4_curve.simulator()
    results = []
    for pick in picks:
        rows = rollout(actor(pick))[h4_curve.DEVELOPMENT:]
        if [r["gap"] for r in rows] != list(gaps):
            raise ValueError("Start order changed")
        summary = h4_curve.summarize(rows)
        results.append(dict(method=pick["method"], seed=pick["seed"], update=pick["update"],
                            checkpoint_sha256=pick["checkpoint_sha256"], outcomes=summary))
        print(pick["method"], pick["seed"], pick["update"], summary["successes"], len(rows), flush=True)
    return results


def paired(results):
    lookup = {(s["method"], s["seed"]): s["outcomes"] for s in results}
    if len(results) != len(METHODS)*len(SEEDS) or len(lookup) != len(results):
        raise ValueError("Missing or duplicate actor")
    summaries, contrasts = {}, []
    for name in METHODS:
        wins = [lookup[name, seed]["successes"] for seed in SEEDS]
        summaries[name] = dict(wins=wins, mean_success=float(np.mean(wins)/COUNT))
    for seed in SEEDS:
        for a, b in combinations(METHODS, 2):
            x, y = (lookup[name, seed]["rows"] for name in (a, b))
            if len(x) != COUNT or [r["gap"] for r in x] != [r["gap"] for r in y]:
                raise ValueError("Different starts")
            wa, wb = ({r["variant"] for r in rows if r["success"]} for rows in (x,y))
            contrasts.append(dict(seed=seed, first=a, second=b, only_first=sorted(wa-wb),
                                  only_second=sorted(wb-wa), both=len(wa & wb), neither=COUNT-len(wa | wb)))
    return dict(seed_order=list(SEEDS), by_method=summaries, paired=contrasts)


def preflight():
    pick = select("nablapo", 92)
    if (pick["update"], pick["wins"]) != (130, 32):
        raise ValueError("Unexpected prior selection")
    result, = evaluate([pick], GAPS)
    stored = read(pick["curve"])["stages"][pick["update"]]["fresh"]
    for key, expected in stored.items():
        if key != "rows" and result["outcomes"][key] != expected:
            raise ValueError(f"Preflight mismatch for {key}")
    for new, old in zip(result["outcomes"]["rows"], stored["rows"], strict=True):
        if any(v != old[k] for k, v in new.items()):
            raise ValueError("Preflight outcome mismatch")
    print("All 32 recorded development rows reproduced exactly")


def confirm(lock_sha256):
    start = time.monotonic()
    picks = verify(lock_sha256)
    dest = ROOT/"development"
    dest.mkdir(exist_ok=False)
    rng = np.random.Generator(np.random.PCG64(EXTRA_SEED))
    gaps, skipped = extra_starts(rng)
    publish(dest/"starts.json", dict(lock=lock_sha256, seed=EXTRA_SEED, skipped=skipped, gaps=gaps.tolist()))
    results = evaluate(picks, gaps)
    publish(dest/"results.json", dict(lock=lock_sha256, starts_sha256=sha(dest/"starts.json"),
                                     elapsed_s=time.monotonic()-start, results=results, **paired(results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--lock-sha256")
    args = parser.parse_args()
    if args.preflight:
        preflight()
    else:
        confirm(args.lock_sha256)
