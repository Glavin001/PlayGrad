"""Paired, fixed non-learning policy evaluation. Raw trajectories remain under runs/."""
from pathlib import Path
import argparse

import numpy as np

from playgrad.files import read, write, sha
from scripts.kinetix_matrix_cases import LONG, rng
from scripts.kinetix_matrix_policy import STRATA, SEED, HORIZON, schedules, signature

RESAMPLES = 10_000
GATE = .05
RESULT = Path("reports/kinetix_matrix_long.json")


def interval(name, differences):
    """Bootstrap paired success differences within the fixed policy strata."""
    gen = rng(name, SEED+1)
    totals = np.zeros(RESAMPLES)
    for start, stop in STRATA.values():
        indices = gen.integers(start, stop, (RESAMPLES, stop-start))
        totals += np.asarray(differences)[indices].sum(1)
    return np.quantile(totals/LONG, [.025, .975]).tolist()


def paired(name, cpu, original):
    if cpu["actions_sha256"] != original["actions_sha256"] or signature(schedules(name)) != cpu["actions_sha256"]:
        raise ValueError("Unmatched action schedules")
    for result in (cpu, original):
        if (len(result["outcome"]) != LONG or len(result["steps"]) != LONG or
                not all(1 <= t <= HORIZON for t in result["steps"])):
            raise ValueError("Incomplete episode set")
    port, ref = [np.array(row["outcome"]) == 1 for row in (cpu, original)]
    difference = port.astype(int)-ref.astype(int)
    delta = float(difference.mean())
    ci = interval(name, difference)
    shared = np.flatnonzero(port & ref)
    original_only = np.flatnonzero(ref & ~port)
    port_only = np.flatnonzero(port & ~ref)
    in_gate = abs(delta) <= GATE
    resolved = max(map(abs, ci)) <= GATE
    if not in_gate:
        status = "outside_gate"
    elif not len(shared):
        status = "no_shared_success"
    elif not resolved:
        status = "interval_unresolved"
    else:
        status = "within_sample"
    return dict(actions_sha256=cpu["actions_sha256"], port=int(port.sum()), original=int(ref.sum()),
                delta=delta, paired_95=ci, point_within_gate=in_gate, status=status,
                shared_successes=len(shared), first_shared_script=int(shared[0]) if len(shared) else None,
                port_only=port_only.tolist(), original_only=original_only.tolist(),
                port_success_mask="".join(map(str, port.astype(int))),
                original_success_mask="".join(map(str, ref.astype(int))),
                port_decisions=sum(cpu["steps"]), original_decisions=sum(original["steps"]),
                calibration_max_abs=cpu["calibration_max_abs"])


def reproduce(root, name, idx, original, cpu):
    """Save the first position discrepancy above the fixed contact scale and terminal observations."""
    steps = [x["steps"][idx] for x in (original, cpu)]
    paths = [root/backend/(name+".npz") for backend in ("original", "port")]
    with np.load(paths[0], allow_pickle=False) as r, np.load(paths[1], allow_pickle=False) as p:
        a, b = r["xy"][idx], p["xy"][idx]
        n = min(steps)
        gap = np.linalg.norm(a[:n]-b[:n], axis=-1)/np.sqrt(50)
        exceed = np.flatnonzero(gap.max(1) > .05)
        when = int(exceed[0]) if len(exceed) else n-1
        return dict(level=name, trace_index=idx, script_sha256=signature(schedules(name)[idx]),
                    outcome=[int(int(row["outcome"][idx]) == 1) for row in (original, cpu)],
                    order=["Jax2D", "MuJoCo"], terminal_steps=steps, decision=when+1,
                    position_gap_exceeds_five_percent=bool(len(exceed)),
                    position_pair=[a[when].tolist(), b[when].tolist()],
                    terminal_positions=[a[steps[0]-1].tolist(), b[steps[1]-1].tolist()])


def aggregate(root, partial=False):
    levels, pending, examples = {}, [], []
    scalar = read(root/"scalar.json") if (root/"scalar.json").exists() else None
    for name in read("locks/inventory.json")["kinetix"]:
        paths = [root/backend/(name+".json") for backend in ("original", "port")]
        if not all(p.exists() for p in paths):
            pending.append(name)
            continue
        original, cpu = map(read, paths)
        try:
            if "error" in cpu or "error" in original:
                raise ValueError([cpu.get("error"), original.get("error")])
            row = paired(name, cpu, original)
            if scalar:
                row["scalar_check"] = scalar["levels"][name]
                if name in scalar["failed"]:
                    row["status"] = "scalar_replay_failed"
            divergences = row["port_only"]+row["original_only"]
            if divergences:
                idx = min(divergences, key=lambda i:min(original["steps"][i], cpu["steps"][i]))
                examples.append((min(original["steps"][idx], cpu["steps"][idx]), name, idx, original, cpu))
            levels[name] = row
        except Exception as exc:
            levels[name] = dict(error=repr(exc))
    valid = [r for r in levels.values() if "error" not in r]
    summary = dict(completed=len(valid), episodes_per_engine=len(valid)*LONG, pending=len(pending),
                   execution_errors=len(levels)-len(valid),
                   shared_positive_levels=sum(r["shared_successes"] > 0 for r in valid),
                   no_original_success=sum(not r["original"] for r in valid),
                   no_port_success=sum(not r["port"] for r in valid),
                   point_within_gate=sum(r["point_within_gate"] for r in valid),
                   scalar_replays=len(scalar["levels"]) if scalar else 0,
                   scalar_failures=scalar["failed"] if scalar else None,
                   port_decisions=sum(r["port_decisions"] for r in valid),
                   original_decisions=sum(r["original_decisions"] for r in valid),
                   statuses={k:sum(r["status"] == k for r in valid) for k in
                             ("within_sample", "outside_gate", "interval_unresolved", "no_shared_success",
                              "scalar_replay_failed")})
    report = dict(summary=summary, levels=levels, pending=pending, seed=SEED, script_strata=STRATA,
                  policy_sha256=sha("scripts/kinetix_matrix_policy.py"), threshold=GATE,
                  interval="2.5 and 97.5 percentiles from 10000 paired resamples within the fixed strata",
                  metric="MuJoCo minus Kinetix binary success rate, 100 continuous open-loop scripts per level",
                  caveats=["Fixed policy panel. Intervals characterize panel variation only. All-equal differences yield zero width.",
                           "No shared successful script leaves parity unverified, even when both fail 100% of trials.",
                           "Within-sample agreement is distinct from learned policy quality or population equivalence."])
    if examples:
        report["minimal_disagreement"] = reproduce(root, *min(examples)[1:])
    print(summary)
    if not partial and (pending or not scalar):
        raise RuntimeError(f"{len(pending)} incomplete level pairs, scalar check present {bool(scalar)}")
    write(root/"progress.json" if partial else RESULT, report)
    if summary["execution_errors"] and not partial:
        raise RuntimeError("See saved failed level records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/kinetix-long"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    aggregate(args.root, args.partial)
