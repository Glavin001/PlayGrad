"""Compare the opt-in split joint solve against the original CPU motion report."""
import numpy as np

from playgrad.files import read, sha, write
from playgrad.joint_impulses import ProjectedLevel, FreeFlightLevel
from playgrad.motion import ACTIONS, paired


def compare(candidate, target):
    frozen = read("reports/motion.json")
    assert frozen["actions"] == ACTIONS
    rows = []
    with np.load("fixtures/motion.npz") as native:
        assert set(native.files) == set(frozen["levels"])
        for name in sorted(native.files):
            level = candidate(name)
            for k, (key, action) in enumerate(ACTIONS.items()):
                baseline = frozen["levels"][name][key]
                trial = paired(level, native[name][k], action)
                old, new = [max(r["p95"].values()) for r in (baseline, trial)]
                diff = new-old
                rows.append(dict(level=name, action=key, joints=len(level.joints),
                                 baseline=old, candidate=new, delta=diff,
                                 change="worse" if diff > 1.e-9 else "better" if diff < -1.e-9 else "same",
                                 baseline_event_mismatch=baseline["first_event_difference"],
                                 candidate_event_mismatch=trial["first_event_difference"],
                                 candidate_p95=trial["p95"], candidate_steps=len(trial["rows"]),
                                 baseline_steps=len(baseline["rows"]),
                                 candidate_peak=[r["peak"] for r in trial["rows"]]))
    summary = {tag: sum(row["change"] == tag for row in rows) for tag in ("worse", "better", "same")}
    summary.update(pairs=len(rows), with_joints=sum(bool(r["joints"]) for r in rows),
                   above_before=sum(r["baseline"] > .05 for r in rows),
                   above_after=sum(r["candidate"] > .05 for r in rows),
                   fixed=sum(r["baseline"] > .05 >= r["candidate"] for r in rows),
                   newly_above=sum(r["candidate"] > .05 >= r["baseline"] for r in rows),
                   event_mismatches=sum(r["candidate_event_mismatch"] is not None for r in rows))
    rows.sort(key=lambda r: -r["delta"])
    write(target, dict(
        candidate=candidate.backend, summary=summary, baseline_sha256=sha("reports/motion.json"),
        fixtures_sha256=sha("fixtures/motion.npz"), actions=ACTIONS, rows=rows,
        metric="Maximum normalized p95 across four channels, absolute change threshold 1e-9.",
        limits=[candidate.__doc__.splitlines()[0],
                "Only the joint projection and force preparation support differentiation in this candidate.",
                "CPU diagnostic. No changes to the default environment, GPU path or training policy."]))
    return summary


if __name__ == "__main__":
    print(compare(ProjectedLevel, "reports/diagnosis-joints.json"))
    print(compare(FreeFlightLevel, "reports/diagnosis-free-flight.json"))
