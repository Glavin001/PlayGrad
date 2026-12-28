"""Validate frozen actor replays and summarize physical slopes on recorded commands."""

import argparse
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from playgrad.windows import SCALES, measure
from scripts.boundary_plan import UPDATES, compare_static, verify_result
from scripts.joint_compile import MODELS, SOURCES
from scripts.modal_run import check_joint_source
from scripts.official_nabla import require
from scripts.transfer_drift import DEST


def derivatives(probe, quantity):
    """First stable adjacent scales as in windows.references, screening clamp changes too."""
    require(quantity in ("score", "velocity") and probe["epsilon"] == list(SCALES), "wrong probe")
    lookup = {(r["lane"], r["binding"], r["epsilon"]): r for r in probe["rows"]}
    pairs = [(lane, b) for lane in range(probe["batch"]) for b in probe["active"]]
    rows = [[lookup[i, b, h] for i, b in pairs] for h in SCALES]
    fd = np.array([[r[quantity]["centered"] for r in block] for block in rows], float)
    require(np.isfinite(fd).all(), "nonfinite FD")
    # Velocity is evaluated after a single decision, with two substeps in both scenes.
    horizon = 1 if quantity == "velocity" else 8

    def flags(r):
        return [
            any(t < 2 * horizon for t in r["contact_switches"]),
            any(t < horizon for t in r["event_or_mask_switches"]),
            r["crosses_control_clamp"],
            r["crosses_motor_zero"],
        ]

    changes = np.array([[flags(r) for r in block] for block in rows], bool)
    changed = changes.any(axis=-1)
    same = np.abs(fd[1:] - fd[:-1]) <= 0.001 + 0.05 * np.abs(fd[:-1])
    stable = same & ~changed[:-1] & ~changed[1:]
    index = np.where(stable.any(axis=0), np.argmax(stable, axis=0), -1)
    ad = np.array([r[quantity]["reverse"] for r in rows[0]], float)
    result = measure(index, fd, ad, changed)
    result.pop(
        "numeric_gate"
    )  # these are correlated checkpoints, not the window protocol's random directions
    result.update(
        changes=dict(
            zip(("contact", "event", "clamp", "zero"), changes.any(axis=0).sum(axis=0).tolist())
        )
    )
    result["selected"] = [
        {
            "update": probe["updates"][i],
            "binding": b,
            "scale": None if j < 0 else SCALES[j],
            "reverse": float(ad[k]),
            "centered": None if j < 0 else float(fd[j, k]),
        }
        for k, ((i, b), j) in enumerate(zip(pairs, index, strict=True))
    ]
    return result


def audit(folder):
    evaluation = verify_result(folder)
    task = evaluation["task"]
    require(not evaluation["cpu_preflight"] and task in SOURCES, "expected device replay")
    plan = read(folder / "reservation.json")["plan"]
    check_joint_source(folder.parent, plan)
    cpu = Path("reports/official/jointed-rules") / folder.name
    proof = read(cpu / "preflight.json")
    require(
        sha(cpu / "preflight.json") == plan["files"]["preflight.json"]
        and all(
            proof[key] == sha(cpu / (key + ".json"))
            for key in ("terminal", "evaluation", "gradients", "speed")
        ),
        "CPU receipt mismatch",
    )
    ref = read(DEST / SOURCES[task] / "drift.json")
    original = np.stack([original_rewards(task, u) for u in UPDATES])
    result = {
        "task": task,
        "source": SOURCES[task],
        "original_goals": sum(r["original"]["outcome"] == "goal" for r in ref["checks"]),
    }
    specialized = evaluation.get("check") in ("joint-static", "joint-profile")
    if specialized:
        previous = folder.parent / plan["official"]["comparison"]
        verify_result(previous)
        result["schedule_comparison"] = compare_static(folder / "coupled", previous / "coupled")
        result["schedule_comparison"]["traces"] = compare_traces(
            previous / "coupled", folder / "coupled"
        )
        result["schedule_comparison"]["previous"] = previous.name
        baseline = cpu.parent / previous.name
        require(
            proof["comparison"]["baseline_gradient"] == sha(baseline / "gradients.json")
            and proof["comparison"]["baseline_speed"] == sha(baseline / "speed.json"),
            "changed CPU preflight baseline",
        )
    if evaluation.get("check") == "joint-profile":
        from scripts.planar_profile import verify_profile

        reference = folder.parent / plan["official"]["profile_parent"]
        verify_result(reference)
        local = verify_profile(cpu, True)
        profile = read(folder / "coupled/profile.json")
        require(
            proof["profile"] == sha(cpu / "profile.json")
            and local["command_sha256"] == profile["command_sha256"]
            and profile["components"]["level"] == local["components"]["level"] == task,
            "profile preflight or command drift",
        )
        result["profile"] = {
            "parent": reference.name,
            "same_gradients": sha(folder / "coupled/gradients.json") == sha(reference / "coupled/gradients.json"),
            "traces": compare_traces(reference / "coupled", folder / "coupled"),
            "components": {
                key: {
                    kind: profile["components"][key][kind]["median_s"] * 1000
                    for kind in ("forward", "recorded_forward", "reverse")
                } for key in ("free", "constraints")
            },
        }
    for label in ("coupled",) if specialized else MODELS:
        base = folder / label
        probe = read(base / "gradients.json")
        speed = read(base / "speed.json")
        model = read(base / "result.json")
        require(
            probe["finite"]
            and probe["disconnected_peak"] == 0
            and speed["last_finite"]
            and speed["last_event_worlds"] == 0,
            "invalid derivatives",
        )
        require(
            speed["backend"] == probe["backend"]
            and speed["device"] == model["runtime"]["device"]
            and "L40S" in speed["device"],
            "unexpected device",
        )
        fixed = []
        for i, u in enumerate(UPDATES):
            with np.load(base / f"{u:06d}.npz") as f:
                fixed.append(float(f["open_rewards"][:8].sum()))
                require(
                    len(f["open_rewards"]) >= 8
                    and all(
                        f["open_actions"][0, r["binding"]] == r["command"]
                        for r in probe["rows"]
                        if r["lane"] == i
                    ),
                    "wrong prefix",
                )
        result[label] = {
            "gradients": {k: derivatives(probe, k) for k in ("score", "velocity")},
            "eight_decision_max_score_error": float(
                np.max(np.abs(original - probe["base"]["score"]))
            ),
            "scan_vs_step_max_score_error": float(
                np.max(np.abs(np.array(fixed) - probe["base"]["score"]))
            ),
            "median_ms": speed["median_s"] * 1000,
            "scaled_seconds": speed["physics_only_scaled_s"],
            "speed_samples": speed["samples_s"],
            "vjp_calls": probe["cumulative_diagnostics"]["bwd_calls"],
            "warnings": model["solver_warnings"],
            "summary": model["summary"],
            "final": model["checks"][-1]["closed"]["outcome"],
            "native_final": model["checks"][-1]["original"]["outcome"],
        }
    return result


def compare_traces(first, second):
    """Report drift at matched decisions even when the same terminal outcome survives."""
    result = {}
    for mode in ("open", "closed"):
        records = []
        for u in UPDATES:
            file = f"{u:06d}.npz"
            with np.load(first / file) as x, np.load(second / file) as y:

                def pair(key, mode=mode):
                    return x[mode + "_" + key], y[mode + "_" + key]

                a, b = pair("events")
                row = {
                    "update": u,
                    "before_steps": len(a),
                    "after_steps": len(b),
                    "same_outcome": bool(a[-1] == b[-1]),
                }
                for name in ("q", "v", "rewards", "actions"):
                    left, right = pair(name)
                    n = min(len(left), len(right))
                    error = np.abs(left[:n] - right[:n])
                    row[name] = float(error.max())
                    if name in ("q", "v"):
                        row[name + "_first_eight"] = float(error[:9].max())
                old, new = pair("scores")
                row["final_score_delta"] = float(new[-1] - old[-1])
                records.append(row)
        result[mode] = {
            "different_outcomes": [r["update"] for r in records if not r["same_outcome"]],
            "different_lengths": [
                r["update"] for r in records if r["before_steps"] != r["after_steps"]
            ],
            "peak_q_first_eight": max(r["q_first_eight"] for r in records),
            "peak_v_first_eight": max(r["v_first_eight"] for r in records),
            "peak_score_delta": max(abs(r["final_score_delta"]) for r in records),
            "rows": records,
        }
    return result


def original_rewards(task, u):
    with np.load(DEST / SOURCES[task] / f"{u:06d}.npz") as f:
        return f["original_rewards"][:8].sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    for folder in args.folders:
        report = audit(folder)
        write(Path("reports/official/jointed-rules") / folder.name / "audit.json", report)
        print(report["task"], report["original_goals"])
        for label in MODELS:
            if label not in report:
                continue
            row = report[label]
            print(label, row["summary"]["closed"], row["median_ms"], row["scaled_seconds"])
