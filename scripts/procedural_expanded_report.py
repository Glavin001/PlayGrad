"""Archive a fixed-size procedural comparison without touching the earlier sweep."""

from datetime import datetime
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts import procedural_controls as suite
from scripts.procedural_expanded import OUT, ROOT, N, provenance

OLD = Path("reports/procedural-sweep")
STAGES = ("generate", "native", "port")


def check_prefix(path, original, n):
    """Retain all old rows and verify the two independent workers reproduced them."""
    with (
        np.load(path, allow_pickle=False) as now,
        np.load(original, allow_pickle=False) as prior,
    ):
        if set(now.files) != set(prior.files):
            raise ValueError("Unexpected evidence schema")
        mismatches = {}
        for k, data in prior.items():
            if len(data) != n:
                raise ValueError("Unexpected old panel length")
            different = (data != now[k][:n]).reshape(n, -1).any(1)
            if different.any():
                mismatches[k] = np.flatnonzero(different).tolist()
        a, b = now["port_hashes"], now["oracle_hashes"]
        if len(set(a) | set(b)) != len(a) + len(b):
            raise ValueError("Reset reuse within or between samples")
        np.testing.assert_array_equal(a, now["heldout_hashes"])
    return {
        "same": not mismatches,
        "changed": mismatches,
        "rows": n,
        "old_sha256": sha(original),
    }


def contributions(row, n):
    # Unlike TV, signed rate differences add exactly. Keep both components.
    port, paired, independent = (
        row[k]["wins"] for k in ("port", "paired", "independent")
    )
    solver = (port - paired) / n
    draw = (paired - independent) / n
    total = (port - independent) / n
    if (
        not np.isclose(solver + draw, total)
        or abs(total) != row["independent_solve_tv"]
    ):
        raise ValueError("Inconsistent success count")
    lo, hi = row["independent_delta_95"]
    return {
        "paired_solver": solver,
        "between_native_pools": draw,
        "overall": total,
        "passed": row["tv_passed"],
        "independent_delta_95": [lo, hi],
        "interval_within_tolerance": lo >= -0.05 and hi <= 0.05,
    }


def separate_invalid(report, archive):
    """Keep every outcome in the denominator. Never call an early NaN a timeout."""
    invalid = []
    with np.load(archive, allow_pickle=False) as data:
        for split, label in (
            ("port", "port"),
            ("heldout", "paired"),
            ("oracle", "independent"),
        ):
            events = data[split + "_events"]
            steps = data[split + "_steps"]
            mask = (events == 0) & (steps < suite.HORIZON)
            for i, j in np.argwhere(mask):
                invalid.append(
                    {
                        "split": split,
                        "index": int(i),
                        "policy": int(j),
                        "step": int(steps[i, j]),
                    }
                )
            for j, name in enumerate(suite.CONTROLS):
                stats = report["policies"][name][label]
                stats["invalid_early_end"] = int(mask[:, j].sum())
                stats["timeouts"] -= stats["invalid_early_end"]
    n = report["episodes_per_policy"]
    for row in report["policies"].values():
        # An invalid episode contributes no observed success. Also bound the
        # implied TV if every invalid result on either side could be a win.
        a, b = row["port"], row["independent"]
        diff = a["wins"] - b["wins"]
        row["worst_case_solve_tv"] = (
            max(abs(diff + a["invalid_early_end"]), abs(diff - b["invalid_early_end"]))
            / n
        )
    return invalid


def save_failure():
    log = ROOT / "native.log"
    content = log.read_text()
    if "RuntimeError: Unexpected early native truncation" not in content:
        raise ValueError("Expected the native guard record")
    start = next(
        line.split()[0]
        for line in content.splitlines()
        if line.endswith("l native started")
    )
    (OUT / "native-stop.txt").write_text(content)
    return {
        "started": start,
        "elapsed_seconds_approx": log.stat().st_mtime
        - datetime.fromisoformat(start).timestamp(),
        "error": "Unexpected early native truncation",
        "log": sha(OUT / "native-stop.txt"),
    }


def summarize():
    suite.ROOT, suite.OUT = ROOT, OUT
    inputs = provenance()
    times = []
    rows = {}
    for size in "sml":
        for stage in STAGES:
            meta = read(ROOT / f"{size}-{stage}.json")
            if (meta["size"], meta["stage"], meta["n"]) != (size, stage, N):
                raise ValueError("Incomplete worker")
            if meta.pop("sources") != inputs:
                raise ValueError("Source mismatch")
            if meta.get("retry"):
                meta["first_attempt"] = save_failure()
            times.append(meta)
        report = suite.summarize(size)
        if report["episodes_per_policy"] != N:
            raise ValueError("Missing episodes")
        invalid = separate_invalid(report, OUT / f"{size}-scores.npz")
        recorded = [
            {
                "split": "oracle",
                "index": r["index"],
                "policy": r["policy"],
                "step": r["step"],
            }
            for time_record in times
            if time_record["size"] == size
            for r in time_record.get("invalid", [])
        ]
        if invalid != recorded:
            raise ValueError(
                "Early terminations differ from the native recovery record"
            )
        prior = OLD / f"{size}-scores.npz"
        old = read(OLD / f"{size}-controls.json")
        if (
            old["traces"] != sha(prior)
            or old["traces"] not in (OUT / "protocol.md").read_text()
        ):
            raise ValueError("Old results changed")
        prefix = check_prefix(OUT / f"{size}-scores.npz", prior, 128)
        rows[size] = {
            "prefix": prefix,
            "invalid": invalid,
            "archive": report["traces"],
            "scenes": sha(ROOT / f"{size}-heldout.jsonl"),
            "policies": {
                k: contributions(row, N) for k, row in report["policies"].items()
            },
            "baseline": {
                k: contributions(row, 128) for k, row in old["policies"].items()
            },
        }
        write(OUT / f"{size}-controls.json", report)
    begin = [datetime.fromisoformat(row["started"]).timestamp() for row in times]
    end = [
        start + row["elapsed_seconds"] for start, row in zip(begin, times, strict=True)
    ]
    cells = [cell for size in rows.values() for cell in size["policies"].values()]
    summary = {
        "locked_protocol_commit": "c792f7b",
        "sources": inputs,
        "report_script": sha(__file__),
        "timings": times,
        "worker_wall_span_seconds": max(end) - min(begin),
        "count": N,
        "episodes": 3 * len(cells) * N,
        "invalid_early_ends": sum(len(row["invalid"]) for row in rows.values()),
        "unchanged_prefix": all(row["prefix"]["same"] for row in rows.values()),
        "cells_passed": sum(c["passed"] for c in cells),
        "intervals_within_tolerance": sum(
            c["interval_within_tolerance"] for c in cells
        ),
        "sizes": rows,
    }
    write(OUT / "summary.json", summary)
    if not summary["unchanged_prefix"]:
        raise RuntimeError(
            "Prior arrays changed. Inspect summary.json before interpreting results."
        )


if __name__ == "__main__":
    summarize()
