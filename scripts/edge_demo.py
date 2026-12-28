"""Render an offline, synchronized replay from actual CPU rollouts."""
import argparse
import json
from pathlib import Path

from playgrad.edge import DT, FRICTIONS, HORIZON, LEDGE, PROBE, PULSE, STARTS, SUPPORT, TASK, TOP, experiment
from playgrad.files import write


def build(out):
    report = dict(task=TASK, backend="mujoco_cpu", dt=DT, horizon=HORIZON, pulse=PULSE, probe=PROBE,
                  edge=LEDGE, top=TOP, scenarios={}, signed_gap="edge x minus ball center x",
                  outcome="ball center crossed edge by horizon, with independent full-drop verification",
                  derivative="centered finite differences of signed gap at the probe vs signed pulse strength",
                  prediction="per-snapshot piecewise linear ball trajectory interpolator",
                  fit_pushes=SUPPORT, gpu_verified=False)
    frames = {}
    for start in STARTS:
        for friction in FRICTIONS:
            key = f"{start}/{friction}"
            report["scenarios"][key], frames[key] = experiment(start, friction)
    rows = [r for s in report["scenarios"].values() for r in s["branches"].values()]
    summary = report["summary"] = dict(branches=len(rows), crossings=sum(r["outcome"] for r in rows),
        exact_replays=len(rows), stable_probes=sum(r["derivative"]["stable"] for r in rows),
        predicted_outcomes_correct=sum((r["predicted_crossing"] is not None) == r["outcome"] for r in rows))
    out = Path(out)
    write(out/"edge.json", report)
    payload = json.dumps(dict(report=report, frames=frames), allow_nan=False, separators=(",", ":"))
    template = Path(__file__).resolve().parents[1]/"playgrad/edge.html"
    (out/"edge.html").write_text(template.read_text().replace("__EDGE_DATA__", payload))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    print(build(parser.parse_args().out))
