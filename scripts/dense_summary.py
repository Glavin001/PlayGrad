"""Offline development curves and elapsed time for the instrumented H4 cohort."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

from playgrad.files import read, sha, write
from reference.h4_dense import GAPS, FRESH_SEED, LEVEL, summarize, transitions
from scripts.h4_select import SEEDS, METHODS, peak
from scripts.phase2 import summarize as receipt

LABEL = {"nablapo": "NablaPO", "ppo": "PPO", "shac": "SHAC", "lr": "NablaPO LR 0.0006"}
NAMES = (*METHODS, "lr")
LIMIT, ACTIONS, TARGET = 256, 256, 26


def log_clock(rows, ppo):
    """Use counter-aligned log time. NablaPO and SHAC number their logs from zero."""
    if len(rows) != LIMIT:
        raise ValueError("Expected 256 logged windows")
    clock = [0.]
    for u, row in enumerate(rows, 1):
        sec = row["elapsed_s" if ppo else "wall_s"]
        if (row["update"] != (u if ppo else u-1) or row["env_steps"] != u*ACTIONS
                or not math.isfinite(sec) or sec <= clock[-1] or row["update_s"] <= 0):
            raise ValueError(f"Inconsistent update clock at {u}")
        clock.append(sec)
    return clock


def threshold(wins, clock, stride, target=TARGET):
    """Spans end at the last observed passing check, without extrapolating until failure."""
    runs = []
    for u in range(0, LIMIT+1, stride):
        if wins[u] < target:
            continue
        if not runs or runs[-1]["last"] != u-stride:
            runs.append(dict(first=u, last=u, checks=1))
        else:
            runs[-1]["last"] = u
            runs[-1]["checks"] += 1
    for row in runs:
        a, b = row["first"], row["last"]
        row.update(span_decisions=(b-a)*ACTIONS, span_s=clock[b]-clock[a])

    def milestone(u):
        return dict(update=u, wins=wins[u], decisions=u*ACTIONS, log_s=clock[u])

    passing = sum(r["checks"] for r in runs)
    longest = max(runs, key=lambda r:(r["checks"],r["span_s"]), default=None)
    return dict(stride=stride, checks=LIMIT//stride+1, passing=passing,
                first=milestone(runs[0]["first"]) if runs else None,
                sustained=next((milestone(r["first"]+2*stride) for r in runs if r["checks"] >= 3), None),
                longest=longest["checks"] if longest else 0,
                longest_span_s=longest["span_s"] if longest else 0., runs=runs)


def outcomes(stages, clock):
    wins = [s["fresh"]["successes"] for s in stages]
    best = peak(wins)
    if len(clock) != len(wins):
        raise ValueError("Score/timestamp count mismatch")

    def point(u):
        panel = stages[u]["fresh"]
        return dict(update=u, decisions=u*ACTIONS, log_s=clock[u], wins=wins[u],
                    score=panel["average_score"], effort=panel["average_effort"],
                    steps=panel["average_steps"], hazards=panel["hazards"], timeouts=panel["timeouts"])

    def first(condition):
        return next((point(u) for u in range(1, LIMIT+1) if condition(wins[u])), None)

    return dict(initial=point(0), first_win=first(lambda n:n>0),
                first_improvement=first(lambda n:n>wins[0]), perfect=first(lambda n:n==len(GAPS)),
                peak=point(best["update"]), peak_occurrences=best["ties"], final=point(LIMIT),
                peak_duration=threshold(wins, clock, 1, best["wins"]),
                mean_wins=mean(wins[1:]), zero_wins=wins[1:].count(0),
                mean_score=mean(s["fresh"]["average_score"] for s in stages[1:]),
                mean_effort=mean(s["fresh"]["average_effort"] for s in stages[1:]),
                grid=[point(u) for u in range(0,LIMIT+1,32)],
                original=threshold(wins, clock, 32), dense=threshold(wins, clock, 1),
                wins=wins, elapsed_log_s=clock)


def validate(panel, run, digests):
    stages = panel["stages"]
    if (panel["fresh_seed"], panel["level"], panel["backend"], len(stages)) != (
            FRESH_SEED, LEVEL, "kinetix_jax2d_cpu", LIMIT+1):
        raise ValueError("Changed development panel")
    if (panel["sources_sha256"] != sha("locks/sources.txt")
            or panel["level_sha256"] != sha(f"upstream/Kinetix/kinetix/levels/{LEVEL}.json")
            or panel["policy_spec_sha256"] != sha(run/"policy_spec.json")):
        raise ValueError("Source or network drift")
    for u, s in enumerate(stages):
        name = f"full_{u:06d}.npz" if u else "actor_000000.npz"
        if (s["update"], s["decisions"], s["snapshot"], s["snapshot_sha256"]) != (
                u, u*ACTIONS, name, digests.get("task/ckpt/"+name)):
            raise ValueError(f"Unverified checkpoint at update {u}")
        rows = s["fresh"]["rows"]
        if s["fresh"] != summarize(rows) or [r["gap"] for r in rows] != GAPS.tolist():
            raise ValueError(f"Unmatched score at update {u}")
        for j, row in enumerate(rows):
            event = row["event"]
            if (row["variant"] != j or event not in (-1,0,1) or row["success"] != (event == 1)
                    or row["terminated"] != bool(event) or row["truncated"] != (event == 0)
                    or not 1 <= row["steps"] <= 256 or (not event and row["steps"] != 256)
                    or not 0 <= row["effort"] <= row["thrust"] <= row["steps"]):
                raise ValueError(f"Invalid outcome at update {u} gap {j}")
    if panel["transitions"] != transitions(stages):
        raise ValueError("Win transitions changed")


def describe(root, method, seed, posted):
    special = method == "nablapo" and seed == 92
    slug = "critic-replay-001" if special else f"dense-{method}-{seed}"
    panel = root/("critic-audit/dense.json" if special else f"dense/{method}-{seed}/dense.json")
    folder = root/"modal"/slug
    run = folder/"task"
    row = dict(method=method, seed=seed, run=slug, curve=str(panel.relative_to(root)), status="missing")
    if not (folder/"receipt.json").exists():
        if panel.exists():
            raise ValueError("Scores without a receipt")
        if (folder/"reservation.json").exists():
            row["status"] = "pending receipt"
        return row
    info = receipt(folder, posted)  # verifies all received file hashes
    row.update(status=info["status"], receipt_sha256=sha(folder/"receipt.json"),
               posted_usd=info["posted_usd"], estimate_usd=info["execution_estimate"],
               function_s=info["seconds"])
    if info["protocol_violation"]:
        row["status"] = "protocol violation"
    if row["status"] != "completed":
        return row
    raw = read(folder/"receipt.json")["hashes"]
    trial = read(run/"trial.json")
    evaluation = read(folder/"evaluation.json")
    expected = "critic-replay" if special else "dense-"+method
    if (info["check"] != expected or evaluation["check"] != expected or
            trial["method"] != ("nablapo" if method=="lr" else method) or
            (trial["seed"], trial["objective"], trial["decisions"], trial["worlds"], trial["noise"],
             trial["horizon"], trial["updates"], trial["uninterrupted"], trial["reset_pool"]) !=
            (seed, "kinetix_native", LIMIT*ACTIONS, 32, .09, 8, LIMIT, True, "fixtures/variants.json")):
        raise ValueError("Wrong trial or sampling budget")
    cfg = read(run/"config.json")
    if method in ("nablapo","lr") and cfg["values"]["learner.targets.lr"] != (.0006 if method=="lr" else .003):
        raise ValueError("Unexpected target learning rate")
    if not special:
        dense = read(run/"dense.json")
        if (len(dense["files"]) != 257 or dense["seed"] != seed
                or any(dense["files"].get(f"full_{u:06d}.npz") != raw[f"task/ckpt/full_{u:06d}.npz"]
                       for u in range(LIMIT+1))):
            raise ValueError("Dense checkpoint archive incomplete")
    ppo = method=="ppo"
    logs = (read(run/"metrics.json") if ppo else
            [json.loads(line) for line in (run/"log.jsonl").read_text().splitlines()])
    clock = log_clock(logs, ppo)
    process = evaluation["learner_process_s"]
    decisions = trial["decisions"]
    row.update(status="awaiting scores", learner_s=trial["train_seconds"], process_s=process,
               process_decisions_s=decisions/process, function_decisions_s=decisions/info["seconds"],
               learner_decisions_s=decisions/trial["train_seconds"], last_log_s=clock[-1],
               first_update_s=logs[0]["update_s"], warm_median_s=median(l["update_s"] for l in logs[1:]),
               later_log_decisions_s=(LIMIT-1)*ACTIONS/(clock[-1]-clock[1]),
               episodes_started=trial["episodes_started"], early_decisions=trial["early_decisions"],
               estimated_per_million=info["execution_estimate"]*1.e6/decisions,
               posted_per_million=(None if info["posted_usd"] is None else info["posted_usd"]*1.e6/decisions))
    if not panel.exists():
        return row
    scores = read(panel)
    validate(scores, run, raw)
    row.update(status="scored", curve_sha256=sha(panel), scoring_cpu_s=scores["elapsed_s"],
               **outcomes(scores["stages"], clock))
    return row


def variability(rows):
    def stats(vals):
        return dict(mean=mean(vals), sd=stdev(vals) if len(vals)>1 else None, min=min(vals), max=max(vals))
    grouped = {}
    for name in NAMES:
        cases = [r for r in rows if r["method"] == name and r["status"] == "scored"]
        if not cases:
            continue
        grouped[name] = dict(seeds=[r["seed"] for r in cases], n=len(cases),
                             peak=stats([r["peak"]["wins"] for r in cases]),
                             final=stats([r["final"]["wins"] for r in cases]),
                             time_mean=stats([r["mean_wins"] for r in cases]),
                             decisions_s=stats([r["process_decisions_s"] for r in cases]),
                             original_passes=sum(bool(r["original"]["sustained"]) for r in cases),
                             dense_passes=sum(bool(r["dense"]["sustained"]) for r in cases))
    return grouped


def build(root=Path("reports")):
    path = root/"modal/billing.json"
    posted = read(path) if path.exists() else dict(as_of=None, hourly_rows={})
    rows = []
    for method in NAMES:
        for seed in SEEDS:
            try:
                rows.append(describe(root, method, seed, posted["hourly_rows"]))
            except (KeyError, ValueError, TypeError, IndexError, OSError, ZeroDivisionError) as exc:
                rows.append(dict(method=method, seed=seed, status="invalid", error=str(exc)))
    return dict(rows=rows, variability=variability(rows), threshold=TARGET, trials=len(GAPS),
                posted_as_of=posted["as_of"], billing_sha256=sha(path) if path.exists() else None,
                selection_seed=FRESH_SEED)


def chart(data):
    """Plot every reported update in the shared 32-start coordinates."""
    groups = [name for name in NAMES if name in data["variability"]]
    height = 228*len(groups)+88
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="{height}" viewBox="0 0 1060 {height}">',
             '<title>H4 wins out of 32 at every training update</title>',
             '<style>text{font:15px system-ui,sans-serif;fill:#314155}.title{font-weight:700;font-size:19px}</style>',
             '<rect width="100%" height="100%" rx="12" fill="#f8fafc"/>',
             '<text x="30" y="31" class="title">H4 wins out of 32</text>']
    colors = dict(zip(SEEDS, ("#00786f","#9e3e10","#6345aa")))
    for i, seed in enumerate(SEEDS):
        if not any(r["status"]=="scored" and r["seed"]==seed for r in data["rows"]):
            continue
        x = 641+i*132
        parts.extend((f'<path d="M{x} 25h28" stroke="{colors[seed]}" stroke-width="3"/>',
                      f'<text x="{x+37}" y="30">Seed {seed}</text>'))
    for idx, method in enumerate(groups):
        floor = idx*228+236
        parts.append(f'<text class="title" x="30" y="{floor-171}">{LABEL[method]}</text>')
        parts.append(f'<rect x="56" y="{floor-152}" width="960" height="152" fill="white"/>')
        for wins in (0, 16, 26, 32):
            y = floor-wins*4.75
            style = 'stroke="#987521" stroke-dasharray="6 4"' if wins==26 else 'stroke="#dbe3ec"'
            parts.append(f'<path d="M56 {y}h960" {style}/><text x="44" y="{y+5}" text-anchor="end">{wins}</text>')
        for u in range(0,LIMIT+1,32):
            x = 56+3.75*u
            parts.append(f'<path d="M{x} {floor}v-152" stroke="#dbe3ec"/><text x="{x}" y="{floor+21}" text-anchor="middle">{u}</text>')
        for r in data["rows"]:
            if r["method"] != method or r["status"] != "scored":
                continue
            line = " ".join(f"{56+3.75*u},{floor-4.75*w}" for u,w in enumerate(r["wins"]))
            parts.append(f'<polyline fill="none" stroke="{colors[r["seed"]]}" stroke-width="2.5" points="{line}"/>')
    parts.extend((f'<text x="535" y="{height-16}" text-anchor="middle">Update  ·  256 decisions each  ·  dashed line at 26 wins</text>', '</svg>'))
    return "\n".join(parts)+"\n"


def render(data):
    rows = data["rows"]
    valid = [r for r in rows if r["status"] == "scored"]
    main = [r for r in valid if r["method"] in METHODS]
    paid = [r for r in rows if r.get("estimate_usd") is not None]
    posted = [r for r in paid if r.get("posted_usd") is not None]

    def tag(r):
        return f'{LABEL[r["method"]]} {r["seed"]}'
    def mark(p):
        return f'{p["update"]} / {p["log_s"]:.2f}s' if p else "—"
    def spread(stats):
        value = f'{stats["mean"]:.2f}'
        return value if stats["sd"] is None else value + f' ± {stats["sd"]:.2f}'
    def money(value):
        return "—" if value is None else f"${value:.5f}"

    lines = ["# H4 development results by checkpoint", "",
             f'Original Jax2D scores are available for **{len(main)}/9 native pilots** and **{len(valid)-len(main)}/3 learning-rate trials**. '
             'The lower-rate runs are a separate intervention. No 100-start panel enters this report.', "",
             'Each point uses the same 32 development gaps. The peak is the earliest maximum including initialization. '
             'The final result always comes from update 256. Means and zero-win counts cover updates 1–256. '
             'Seed 92 for NablaPO uses the instrumented critic replay, which differs from the earlier native pilot.', ""]
    if valid:
        lines.extend(["![Per-update success curves](wins.svg)", "", "## Wins across seeds", "",
                      "Values show the mean and sample standard deviation across scored training seeds. "
                      "One available seed has no variability estimate. Compare methods over common seeds only.", "",
                      "| Method | Seeds | Peak wins | Final wins | Mean wins by update | Grid sustained | Dense sustained |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        for method, v in data["variability"].items():
            seeds = ", ".join(map(str,v["seeds"]))
            lines.append(f'| {LABEL[method]} | {seeds} | {spread(v["peak"])} | {spread(v["final"])} | '
                         f'{spread(v["time_mean"])} | {v["original_passes"]}/{v["n"]} | {v["dense_passes"]}/{v["n"]} |')
        lines.extend(["", "## Original checkpoint grid", "",
                      "Wins out of 32. Every grid interval covers 8,192 decisions. Each run links to its 257 original-runtime evaluations.", "",
                      "| Run | 0 | 32 | 64 | 96 | 128 | 160 | 192 | 224 | 256 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in valid:
            grid = " | ".join(str(p["wins"]) for p in r["grid"])
            lines.append(f'| [{tag(r)}](../{r["curve"]}) | {grid} |')
        lines.extend(["","## Peaks, stability and control effort", "",
                      "The peak column gives wins, update and elapsed log time. Effort is the mean sum of squared applied thrust through first termination or timeout, including failed episodes. "
                      "Score is the mean sum of native rewards.", "",
                      "| Run | Peak @ update / time | Mean wins | Zero-win updates | Peak effort | Final effort | Final score | Final hazards | Final timeouts |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in valid:
            a, f = r["peak"], r["final"]
            lines.append(f'| {tag(r)} | {a["wins"]} @ {mark(a)} | {r["mean_wins"]:.2f} | {r["zero_wins"]} | '
                         f'{a["effort"]:.2f} | {f["effort"]:.2f} | {f["score"]:.3f} | {f["hazards"]} | {f["timeouts"]} |')
        lines.extend(["", "## First wins and time at peak", "",
                      "First win and improvement use trained checkpoints. Improvement means more wins than at initialization. "
                      "Peak counts include initialization. Durations measure the span between the first and last observations in the longest continuous streak at the peak.", "",
                      "| Run | First win | First improvement | First 32/32 | Peak observations | Longest peak streak | Span (s) |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for r in valid:
            d = r["peak_duration"]
            lines.append(f'| {tag(r)} | {mark(r["first_win"])} | {mark(r["first_improvement"])} | {mark(r["perfect"])} | '
                         f'{r["peak_occurrences"]} | {d["longest"]} | {d["longest_span_s"]:.3f} |')
        lines.extend(["", "## When the policy reached 26 wins", "",
                      "Each time entry gives the update number and seconds on the training log. One update is 256 decisions. "
                      "Sustained success requires three consecutive passing checks. The original grid checks every 32 updates. "
                      "The dense diagnostic checks every update. A dash means the criterion was never observed. "
                      "The span runs from the first through the last passing observation in the longest dense streak. A single observation has zero measured span.", "",
                      "| Run | First grid | Third grid | First dense | Third dense | Dense passes / 257 | Longest dense streak | Span (s) |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for r in valid:
            a, b = r["original"], r["dense"]
            lines.append(f'| {tag(r)} | {mark(a["first"])} | {mark(a["sustained"])} | {mark(b["first"])} | '
                         f'{mark(b["sustained"])} | {b["passing"]} | {b["longest"]} | {b["longest_span_s"]:.3f} |')
    lines.extend(["", "## Run availability and cost", "",
                  "Process time includes Python startup and training. Throughput divides 65,536 decisions by that process time. "
                  "Function time includes device setup and evaluation, plus the extra derivative probes in the seed-92 critic replay. "
                  "The original-runtime CPU scores are separate. Log time starts inside each trainer and includes its first update compilation. "
                  "It is unsuitable for a formal wall-time threshold.", "",
                  "| Run | Status | Learner process (s) | Decisions/s | Function (s) | CPU scoring (s) | Execution estimate | Posted |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in rows:
        def val(key, fmt=".2f"):
            return format(r[key],fmt) if r.get(key) is not None else "—"
        label = f'[{tag(r)}](../modal/{r["run"]}/receipt.json)' if r.get("receipt_sha256") else tag(r)
        lines.append(f'| {label} | {r["status"]} | {val("process_s")} | {val("process_decisions_s",",.0f")} | '
                     f'{val("function_s")} | {val("scoring_cpu_s")} | {money(r.get("estimate_usd"))} | {money(r.get("posted_usd"))} |')
    estimate = money(sum(r["estimate_usd"] for r in paid)) if paid else "unavailable"
    billed = money(sum(r["posted_usd"] for r in posted)) if posted else "unavailable"
    lines.extend(["", f'Estimated execution cost across {len(paid)} receipts is {estimate}. '
                  f'The posted subtotal across {len(posted)} receipts is {billed} as of {data["posted_as_of"] or "the latest available billing snapshot"}. '
                  'An absent billing row is unknown. Execution estimates exclude build, idle and startup charges. Do not add estimates to posted amounts.', "",
                  "See [machine-readable details](summary.json) for checkpoint times, exact passing intervals, decision counts, first wins, sustained crossings and missing-run diagnostics. "
                  "Regenerate with `python scripts/dense_summary.py` in the Linux dev service.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("reports"))
    args = parser.parse_args()
    report = build(args.root)
    out = args.root/"dense"
    write(out/"summary.json",report)
    (out/"wins.svg").write_text(chart(report))
    (out/"summary.md").write_text(render(report))
    for row in report["rows"]:
        print(row["method"],row["seed"],row["status"],row.get("error",""))
    if any(r["status"]=="invalid" for r in report["rows"]):
        raise SystemExit("Invalid runs excluded from summary")
