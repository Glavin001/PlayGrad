"""Compare existing wheel and arm histories without importing a trainer or starting a rollout."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from playgrad.files import read, sha, write
from reference.family_dense import summarize, transitions
from scripts.phase2 import summarize as receipt

LEVELS = {"wheel": "s/h2_one_wheel_car", "arm": "m/arm_left"}
TITLES = {"wheel": "One-wheel car", "arm": "Left arm"}
METHODS = {"nablapo": "NablaPO", "ppo": "PPO", "shac": "SHAC"}
COLORS = {"nablapo": "#007569", "ppo": "#af4510", "shac": "#5643a9"}
SEEDS = (90, 92, 93)
GRID = (0, 16, 32, 48, 64)
COUNT, WIDTH, TARGET = 64, 128, 26


def validate_rows(stage, active):
    """Check each row and recompute both summaries. Variant 0 is canonical."""
    rows = [stage["canonical"], *stage["fresh"]["rows"]]
    if len(rows) != 33:
        raise ValueError("Missing velocity variants")
    for j, row in enumerate(rows):
        event = row["event"]
        if (
            row["variant"] != j
            or event not in (-1, 0, 1)
            or row["success"] != (event == 1)
            or row["hazard"] != (event == -1)
            or row["terminated"] != bool(event)
            or row["truncated"] != (event == 0)
            or not 1 <= row["steps"] <= 256
            or (not event and row["steps"] != 256)
            or not 0 <= row["contact_steps"] <= row["steps"]
            or not 0 <= row["effort"] <= len(active) * row["steps"]
            or not math.isfinite(row["score"])
        ):
            raise ValueError(f"Inconsistent physical result at variant {j}")
        action, raw = row["opening_action"], row["opening_raw"]
        if (
            len(action) != 6
            or len(raw) != len(active)
            or not all(map(math.isfinite, raw))
            or any(v != 0 for k, v in enumerate(action) if k not in active)
            or any(action[b] != min(1.0, max(-1.0, v)) for b, v in zip(active, raw))
        ):
            raise ValueError(f"Unexpected opening motor command at variant {j}")
    if stage["all"] != summarize(rows) or stage["fresh"] != dict(summarize(rows[1:]), rows=rows[1:]):
        raise ValueError("Incorrect summary")


def validate_panel(data, level, method, reset, snapshots):
    active = [0] if level == "wheel" else [0, 1]
    if (
        data["level"],
        data["method"],
        data["active"],
        data["fresh_seed"],
        data["reset_sha256"],
        data["backend"],
        data["source_sha256"],
    ) != (
        LEVELS[level],
        method,
        active,
        95002,
        reset,
        "kinetix_jax2d_cpu",
        sha("locks/sources.txt"),
    ):
        raise ValueError("Changed task, source, control layout or velocity panel")
    stages = data["stages"]
    if len(stages) != COUNT + 1 or len(snapshots) != COUNT + 1:
        raise ValueError("Expected all 65 evaluation checkpoints")
    if sorted(u for batch in data["batches"] for u in batch["updates"]) != list(range(COUNT + 1)):
        raise ValueError("Incomplete evaluation batches")
    for i, stage in enumerate(stages):
        if (
            stage["update"],
            stage["decisions"],
            stage["snapshot"],
            stage["snapshot_sha256"],
        ) != (i, i * WIDTH, f"actor_{i:06d}.npz", snapshots[i]["actor"]):
            raise ValueError(f"Different evaluated actor at update {i}")
        validate_rows(stage, active)
    if data["transitions"] != transitions(stages):
        raise ValueError("Inconsistent win-set transitions")


def clock(logs, ppo):
    # PPO reports the time spent inside each update, not cumulative wall time.
    if len(logs) != COUNT:
        raise ValueError("Missing learner timestamps")
    stamps = [0.0]
    for u, row in enumerate(logs, 1):
        now = stamps[-1] + row["update_s"] if ppo else row["wall_s"]
        if (
            not math.isfinite(now)
            or now <= stamps[-1]
            or row["update_s"] <= 0
            or row["env_steps"] != WIDTH * u
            or row["update"] != (u if ppo else u - 1)
        ):
            raise ValueError("Unmatched training clock")
        stamps.append(now)
    return stamps


def describe_curve(stages, stamps):
    entries = []
    for stage, stamp in zip(stages, stamps, strict=True):
        p = stage["fresh"]
        entries.append(
            {
                "update": stage["update"],
                "decisions": stage["decisions"],
                "log_s": stamp,
                "wins": p["successes"],
                "all_wins": stage["all"]["successes"],
                "canonical": stage["canonical"]["event"],
                "effort": p["average_effort"],
                "steps": p["average_steps"],
                "score": p["average_score"],
                "hazards": p["hazards"],
                "timeouts": p["timeouts"],
                "contact_steps": mean(r["contact_steps"] for r in p["rows"]),
                "saturated_starts": sum(any(abs(x) >= 1 for x in r["opening_raw"]) for r in p["rows"]),
            }
        )

    def crossing(stride):
        run = longest = 0
        sustained = None
        for point in entries[::stride]:
            run = run + 1 if point["wins"] >= TARGET else 0
            longest = max(longest, run)
            if run == 3 and sustained is None:
                sustained = point["update"]
        return {"first_sustained": sustained, "longest": longest}

    def first(n):
        return next((p["update"] for p in entries[1:] if p["wins"] >= n), None)

    return {
        "points": entries,
        "peak": max(entries, key=lambda p: p["wins"]),
        "final": entries[-1],
        "mean_wins": mean(p["wins"] for p in entries[1:]),
        "mean_effort": mean(p["effort"] for p in entries[1:]),
        "zero_wins": sum(p["wins"] == 0 for p in entries[1:]),
        "first_win": first(1),
        "first_threshold": first(TARGET),
        "first_perfect": first(32),
        "grid": crossing(16),
        "dense": crossing(1),
    }


def pilot(root, level, method, seed, anchor, posted):
    slug = f"{level}-{method}-{seed}"
    folder = root / "modal" / ("dense-" + slug)
    task = folder / "task"
    panel = root / "dense" / slug / "dense.json"
    row = {"task": level, "method": method, "seed": seed, "run": folder.name, "status": "missing"}
    if not (folder / "receipt.json").exists():
        if panel.exists():
            raise ValueError("Score without receipt")
        if (folder / "reservation.json").exists():
            row["status"] = "pending receipt"
        return row

    audit = receipt(folder, posted)
    row.update(
        status=audit["status"],
        receipt_sha256=sha(folder / "receipt.json"),
        function_s=audit["seconds"],
        estimate_usd=audit["execution_estimate"],
        posted_usd=audit["posted_usd"],
    )
    if audit["protocol_violation"]:
        row["status"] = "protocol violation"
    if row["status"] != "completed":
        return row

    trained = read(task / "training.json")
    history = read(task / "history.json")
    hashes = read(folder / "receipt.json")["hashes"]
    if (
        audit["check"] != "family-dense-" + method
        or trained["level"] != LEVELS[level]
        or trained["method"] != method
        or trained["seed"] != seed
        or trained["training_resets"] != 128
        or trained["objective"] != "kinetix_native"
        or trained["transitions"] != COUNT * WIDTH
        or not trained["uninterrupted"]
        or trained["updates"] != COUNT
        or trained["checkpoints"] != list(range(COUNT + 1))
    ):
        raise ValueError("Unmatched family run")
    reference = read(root / "modal" / f"native-{level}-001" / "task/training.json")
    if any(
        trained[k] != reference[k] for k in ("scene_sha256", "xml_sha256", "active", "reset_pool_sha256")
    ):
        raise ValueError("Unmatched training package or reset velocities")
    if (
        not history["uninterrupted"]
        or history["method"] != method
        or history["updates"] != COUNT
        or len(history["rows"]) != COUNT + 1
        or history["windows"] != hashes["task/windows.npz"]
    ):
        raise ValueError("Incomplete learner history")
    for i, item in enumerate(history["rows"]):
        if (
            item["update"] != i
            or item["env_steps"] != WIDTH * i
            or any(item[k] != hashes[f"task/ckpt/{k}_{i:06d}.npz"] for k in ("full", "actor"))
        ):
            raise ValueError(f"Unverified learner snapshot at update {i}")
    ppo = method == "ppo"
    logs = (
        read(task / "metrics.json")
        if ppo
        else [json.loads(line) for line in (task / "log.jsonl").read_text().splitlines()]
    )
    stamps = clock(logs, ppo)
    row.update(
        status="awaiting scores",
        trainer_s=trained["train_seconds"],
        decisions_s=trained["transitions"] / trained["train_seconds"],
        episodes=trained["episode_starts"],
        trainer_clock="summed update_s" if ppo else "wall_s",
    )
    for backend in ("nabla_cuda", "mujoco_cpu"):
        file = task / f"{backend}.json"
        if file.exists():
            other = read(file)
            if (
                other["level"] != LEVELS[level]
                or other["backend"] != backend
                or other["trained"]["trials"] != 33
                or other["active"] != trained["active"]
            ):
                raise ValueError(f"Incompatible {backend} panel")
            row[backend] = {"wins": other["trained"]["successes"], "reset_sha256": other["reset_sha256"]}
    if not panel.exists():
        return row
    scores = read(panel)
    if scores["policy_spec_sha256"] != hashes["task/policy_spec.json"]:
        raise ValueError("Mismatched actor spec")
    validate_panel(scores, level, method, anchor["reset_sha256"], history["rows"])
    return dict(
        row,
        status="scored",
        panel=str(panel.relative_to(root / "dense")),
        panel_sha256=sha(panel),
        scoring_s=scores["elapsed_s"],
        reset_sha256=scores["reset_sha256"],
        **describe_curve(scores["stages"], stamps),
    )


def build(root=Path("reports"), seeds=None):
    root = Path(root)
    if seeds is None:
        seeds = [
            s
            for s in SEEDS
            if s == 90
            or any(
                (root / "modal" / f"dense-{level}-{name}-{s}").exists()
                or (root / "dense" / f"{level}-{name}-{s}").exists()
                for level in LEVELS
                for name in METHODS
            )
        ]
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS):
        raise ValueError("Choose distinct supported family seeds")
    billing = root / "modal/billing.json"
    posted = read(billing) if billing.is_file() else {"as_of": None, "hourly_rows": {}}
    rows, anchors, groups = [], {}, []
    for level, level_id in LEVELS.items():
        panel = root / "dense" / f"family-{level}-preflight.json"
        anchor = read(panel)
        if (
            anchor["level"] != level_id
            or anchor["comparison"] != {"trials": 165, "differences": []}
            or [s["update"] for s in anchor["stages"]] != list(GRID)
        ):
            raise ValueError("Incorrect preflight anchor")
        for stage in anchor["stages"]:
            validate_rows(stage, anchor["active"])
        anchors[level] = {
            "file": panel.name,
            "sha256": sha(panel),
            "wins": [s["fresh"]["successes"] for s in anchor["stages"]],
            "score": [s["fresh"]["average_score"] for s in anchor["stages"]],
        }
        for name in METHODS:
            cases = []
            for seed in seeds:
                try:
                    row = pilot(root, level, name, seed, anchor, posted["hourly_rows"])
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    ZeroDivisionError,
                ) as exc:
                    row = {
                        "task": level,
                        "method": name,
                        "seed": seed,
                        "status": "invalid",
                        "error": str(exc),
                    }
                rows.append(row)
                if row["status"] == "scored":
                    cases.append(row)
            if cases:
                final = [c["final"]["wins"] for c in cases]
                groups.append(
                    {
                        "task": level,
                        "method": name,
                        "seeds": [c["seed"] for c in cases],
                        "final_mean": mean(final),
                        "final_sd": stdev(final) if len(final) > 1 else None,
                        "peak_mean": mean(c["peak"]["wins"] for c in cases),
                        "mean_wins": mean(c["mean_wins"] for c in cases),
                    }
                )
    return {
        "seeds": list(seeds),
        "rows": rows,
        "anchors": anchors,
        "variability": groups,
        "posted_as_of": posted["as_of"],
    }


def chart(data, level):
    height = 132 + 246 * len(data["seeds"])
    label = TITLES[level]
    rows = [r for r in data["rows"] if r["task"] == level and r["status"] == "scored"]
    reference = data["anchors"][level]
    scores = [
        0.0,
        *reference["score"],
        *(p["score"] for r in rows for p in r["points"]),
    ]
    low, high = min(scores), max(scores)
    pad = (high - low) * 0.06 or 0.01
    axes = [
        ("wins", "Wins / 32", 0, 32),
        ("score", "Mean native return", low - pad, high + pad),
    ]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" width="1000" height="{height}" role="img">',
        f"<title>{label} · Original Kinetix performance by update</title>",
        (
            "<style>text{font:14px sans-serif;fill:#243c4f} .h{font-size:24px;font-weight:bold}"
            ".t{font-size:15px;font-weight:bold}.tick{font-size:12px;fill:#486278}</style>"
        ),
        '<rect width="100%" height="100%" fill="#f5f8fa"/>',
        f'<text class="h" x="32" y="37">{label} · Original Kinetix</text>',
        f'<text x="968" y="34" text-anchor="end">{len(rows)} of {len(data["seeds"]) * 3} dense panels available</text>',
    ]
    for i, method in enumerate(METHODS):
        x = 32 + 110 * i
        out.extend(
            [
                f'<path stroke="{COLORS[method]}" stroke-width="3" d="M{x},65h20"/>',
                f'<text x="{x + 26}" y="70">{METHODS[method]}</text>',
            ]
        )
    out.extend(
        [
            '<circle cx="399" cy="65" r="4" fill="#68747d"/>',
            '<text x="411" y="70">Earlier NablaPO run · five checkpoints only</text>',
            '<path stroke="#9a6a1b" stroke-dasharray="4 3" d="M782,65h24"/>',
            '<text x="811" y="70">26 wins</text>',
        ]
    )
    for j, seed in enumerate(data["seeds"]):
        available = [r for r in rows if r["seed"] == seed]
        missing = [METHODS[k] for k in METHODS if all(r["method"] != k for r in available)]
        note = "Waiting for " + ", ".join(missing) if missing else "All methods scored"
        y0 = 124 + 246 * j
        out.append(f'<rect x="20" width="960" y="{y0 - 37}" height="234" rx="12" fill="white"/>')
        out.append(f'<text class="t" x="42" y="{y0 - 13}">Seed {seed}</text>')
        out.append(f'<text x="958" y="{y0 - 13}" text-anchor="end">{note}</text>')
        for col, (key, title, ymin, ymax) in enumerate(axes):
            x0 = 90 + 472 * col

            def x(u, x0=x0):
                return x0 + 390 * u / COUNT

            def y(v, y0=y0, ymin=ymin, ymax=ymax):
                return y0 + 153 - 128 * (v - ymin) / (ymax - ymin)

            out.append(f'<text x="{x0}" class="t" y="{y0 + 8}">{title}</text>')
            for k in range(5):
                v = ymin + k * (ymax - ymin) / 4
                out.extend(
                    [
                        f'<path stroke="#dee7ed" d="M{x0},{y(v):.2f}h390"/>',
                        f'<text class="tick" x="{x0 - 8}" y="{y(v) + 4:.2f}" text-anchor="end">{v:.3g}</text>',
                        f'<text class="tick" x="{x(16 * k)}" y="{y0 + 170}" text-anchor="middle">{16 * k}</text>',
                    ]
                )
            if key == "wins":
                out.append(f'<path stroke="#9a6a1b" stroke-dasharray="4 3" d="M{x0},{y(TARGET)}h390"/>')
            for r in available:
                points = " ".join(f"{x(p['update']):.2f},{y(p[key]):.2f}" for p in r["points"])
                out.append(
                    f'<polyline fill="none" stroke-width="2" stroke="{COLORS[r["method"]]}" '
                    f'points="{points}"><title>{METHODS[r["method"]]} · {title}</title></polyline>'
                )
            for u, v in zip(GRID, reference[key], strict=True):
                out.append(f'<circle cx="{x(u)}" cy="{y(v):.2f}" r="3.6" fill="#68747d" stroke="white"/>')
            out.append(
                f'<text class="tick" x="{x0 + 195}" y="{y0 + 187}" text-anchor="middle">Update</text>'
            )
    out.extend(
        [
            f'<text x="32" y="{height - 15}">Each update adds 128 training decisions. Both plots exclude the canonical reset. Traces can overlap.</text>',
            "</svg>",
        ]
    )
    return "\n".join(out) + "\n"


def fmt(value, places=1):
    return "—" if value is None else f"{value:.{places}f}"


def table(lines, headings, rows):
    lines.extend(["", "| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)])
    for row in rows:
        if len(row) != len(headings):
            raise ValueError("Uneven report table")
        lines.append("| " + " | ".join("—" if v is None else str(v) for v in row) + " |")
    lines.append("")


def render(data):
    rows = data["rows"]
    total = sum(r["status"] == "scored" for r in rows)
    out = [
        "# Wheel and arm in original Kinetix",
        "",
        (
            f"**{total} of {len(rows)} dense panels verified.** Each panel evaluates 65 frozen policies on the same 32 velocity "
            "variants for its level (seed 95002). The geometry stays fixed. The canonical reset is scored separately. "
            "These development comparisons measure sensitivity to starting velocity within a level."
        ),
        "",
        (
            "Training uses the native Kinetix objective over 8,192 decisions. Each update adds 128 decisions. "
            "Update 0 is initialization. Peaks use the earliest tie including initialization. Means and first crossings "
            "cover updates 1–64. A dash means unavailable or never reached. "
            "The [JSON report](family-summary.json) includes every update and hashes of its source panels."
        ),
        "",
    ]
    for level, level_id in LEVELS.items():
        task_rows = [r for r in rows if r["task"] == level]
        scored = [r for r in task_rows if r["status"] == "scored"]
        ref = data["anchors"][level]
        out.extend(
            [
                f"## {TITLES[level]} · `{level_id}`",
                "",
                f"![{TITLES[level]} wins and native return by update](family-{level}.svg)",
                "",
                "The [earlier NablaPO preflight]("
                + ref["file"]
                + ") recorded "
                + ", ".join(map(str, ref["wins"]))
                + " wins at updates 0, 16, 32, 48 and 64. "
                "Those five points are for context only and are excluded from the dense comparisons.",
            ]
        )
        results = []
        for r in task_rows:
            prefix = [METHODS[r["method"]], r["seed"]]
            if r["status"] == "scored":
                p = r["peak"]
                results.append(
                    prefix
                    + [f"[scored]({r['panel']})"]
                    + [r["points"][u]["wins"] for u in GRID]
                    + [
                        f"{p['wins']} @ {p['update']}",
                        fmt(r["mean_wins"]),
                        r["zero_wins"],
                    ]
                )
            else:
                results.append(prefix + [r["status"]] + [None] * 8)
        table(
            out,
            [
                "Method",
                "Seed",
                "Status",
                "0",
                "16",
                "32",
                "48",
                "64",
                "Peak @ update",
                "Mean wins",
                "Zero-win updates",
            ],
            results,
        )
        if not scored:
            continue
        out.extend(
            [
                "### First crossings by update",
                "",
                (
                    "The descriptive threshold is 26/32 wins (at least 80%). Sustained means the third consecutive qualifying "
                    "check at the given cadence, counting initialization. The 16-update cadence can miss reversals between checks."
                ),
            ]
        )
        table(
            out,
            [
                "Method",
                "Seed",
                "≥1",
                "≥26",
                "32",
                "Sustained every update",
                "Sustained every 16",
                "Longest streak in updates",
            ],
            [
                [
                    METHODS[r["method"]],
                    r["seed"],
                    r["first_win"],
                    r["first_threshold"],
                    r["first_perfect"],
                    r["dense"]["first_sustained"],
                    r["grid"]["first_sustained"],
                    r["dense"]["longest"],
                ]
                for r in scored
            ],
        )
        out.extend(
            [
                "### Final policy",
                "",
                (
                    "Return sums native reward. Effort sums squared applied controls across all decisions. "
                    "The table gives means over 32 variants for return, effort and steps. "
                    "The last three columns count wins including the canonical reset on each backend."
                ),
            ]
        )
        table(
            out,
            [
                "Method",
                "Seed",
                "Canonical",
                "Hazards",
                "Timeouts",
                "Return",
                "Effort",
                "Steps",
                "Original /33",
                "Nabla /33",
                "MuJoCo /33",
            ],
            [
                [
                    METHODS[r["method"]],
                    r["seed"],
                    {-1: "hazard", 0: "timeout", 1: "win"}[f["canonical"]],
                    f["hazards"],
                    f["timeouts"],
                    fmt(f["score"], 4),
                    fmt(f["effort"]),
                    fmt(f["steps"]),
                    f["all_wins"],
                    r.get("nabla_cuda", {}).get("wins"),
                    r.get("mujoco_cpu", {}).get("wins"),
                ]
                for r in scored
                for f in [r["final"]]
            ],
        )
        if len(data["seeds"]) > 1:
            out.append("### Between-seed variation in wins out of 32")
            table(
                out,
                [
                    "Method",
                    "Scored seeds",
                    "Mean final",
                    "Sample SD of final",
                    "Mean peak",
                    "Mean over updates 1–64",
                ],
                [
                    [
                        METHODS[g["method"]],
                        ", ".join(map(str, g["seeds"])),
                        fmt(g["final_mean"]),
                        fmt(g["final_sd"]),
                        fmt(g["peak_mean"]),
                        fmt(g["mean_wins"]),
                    ]
                    for g in data["variability"]
                    if g["task"] == level
                ],
            )
    out.extend(
        [
            "## Training and evaluation time",
            "",
            (
                "Throughput divides 8,192 decisions by each learner’s reported training seconds. The function duration "
                "covers the remote invocation. Original Kinetix evaluation runs separately on CPU. The per-update JSON "
                "clock sums update durations for PPO and uses cumulative learner wall time for NablaPO and SHAC. "
                "Only posted amounts represent billed costs. An absent posting does not imply a free run."
            ),
        ]
    )
    if data["posted_as_of"]:
        out.append(f"Billing checked through {data['posted_as_of']}.")
    table(
        out,
        [
            "Run",
            "Train s",
            "Decisions/s",
            "Function s",
            "Original CPU s",
            "Est. USD",
            "Posted USD",
        ],
        [
            [
                r["run"],
                fmt(r.get("trainer_s")),
                fmt(r.get("decisions_s")),
                fmt(r.get("function_s")),
                fmt(r.get("scoring_s")),
                fmt(r.get("estimate_usd"), 5),
                fmt(r.get("posted_usd"), 5),
            ]
            for r in rows
        ],
    )
    for r in rows:
        if "error" in r:
            out.append(f"- {r['run']} failed validation with `{r['error']}`.")
    return "\n".join(out).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("reports"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    args = parser.parse_args()
    report = build(args.root, args.seeds)
    directory = args.root / "dense"
    write(directory / "family-summary.json", report)
    (directory / "family-summary.md").write_text(render(report))
    for level in LEVELS:
        (directory / f"family-{level}.svg").write_text(chart(report, level))
    for row in report["rows"]:
        print(row["run"], row["status"], row.get("error", ""))
    if any(row["status"] in {"invalid", "protocol violation"} for row in report["rows"]):
        raise SystemExit("Some reports failed verification")


if __name__ == "__main__":
    main()
