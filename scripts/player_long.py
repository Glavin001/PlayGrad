"""Compare native returns and end conditions. Report final visible-state errors separately."""

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from playgrad.files import sha, write
from playgrad.player_episode import Episode
from reference.player_long import GAMES, HORIZON, OUT, SCALE, cases
from scripts.player_matrix import TOLERANCE, compare, project


def replay(game, ep, *, enable_domains=False):
    task = "player1/" + game
    env = Episode(task, HORIZON)
    row = {"seed": ep["seed"], "kind": ep["kind"], "options": ep["options"]}
    try:
        if "error" in ep:
            raise RuntimeError(ep["error"])
        if ep["actual_seed"] != ep["seed"] or ep["actual_difficulty"] not in (
            None,
            ep["options"].get("difficulty", 1),
        ):
            raise ValueError("observed reset does not match seed or difficulty")
        # Domain rendering and scene layout ports need separate certification.
        # Record how their browser trials compare with unperturbed gameplay,
        # and never count these diagnostics as supported perturbed resets.
        diagnostic = ep["kind"].startswith("domain_") and not enable_domains
        row["diagnostic_baseline_only"] = diagnostic
        s = env.reset(ep["seed"], {} if diagnostic else ep["options"])
        history = ep["rows"]
        if (
            not history
            or len(history) > len(ep["actions"])
            or (len(history) != len(ep["actions"]) and not history[-1][3])
        ):
            raise ValueError("incomplete reference")
        fields = ["time", "score", "reward", "terminated", "reason", "outcome"]
        errors = {}
        native = []
        local = []
        for i, (command, expected) in enumerate(zip(ep["actions"], history), 1):
            s = env.step(command)
            actual = [
                s["ticks"] * 1000 / 60,
                s["score"],
                s["reward"],
                s["terminated"],
                s.get("reason") if s["terminated"] else None,
                "fail" if s["terminated"] else None,
            ]
            native.append(expected[2])
            local.append(s["reward"])
            issues = {}
            compare(
                dict(zip(fields, expected)),
                dict(zip(fields, actual)),
                "",
                errors,
                issues,
            )
            if issues:
                row.setdefault("first", {"step": i, **next(iter(issues.values()))})
        if len(history) == HORIZON and not s["terminated"] and not s["truncated"]:
            raise ValueError("time limit not observed")
        if s["terminated"] or s["truncated"]:
            try:
                env.step({})
            except RuntimeError:
                pass
            else:
                raise ValueError("stepped after end")
        issues = {}
        spatial = {}
        # The reference is continuing. Remove only the training wrapper flag.
        compare(
            ep["final"],
            project(task, dict(s, truncated=False), ep["seed"]),
            "",
            spatial,
            issues,
        )
        if issues:
            row["final_difference"] = next(iter(issues.values()))
        row.update(
            steps=env.count,
            errors=errors,
            reference=math.fsum(native),
            local=math.fsum(local),
            truncated=s["truncated"],
            terminated=s["terminated"],
            native_terminal=history[-1][3],
            final_errors=spatial,
        )
    except Exception as exc:  # noqa: BLE001 - surface all failed trials in the report
        row.update(error=repr(exc), steps=env.count)
    return row


def paired(data):
    avg = mean(data)
    # Two-sided Student t, df = 99. Native reward units fixed at capture.
    half_width = 1.9842169515 * stdev(data) / math.sqrt(len(data))
    return {
        "mean": avg,
        "ci95": [avg - half_width, avg + half_width],
        "max_abs": max(map(abs, data)),
        "mean_abs": mean(map(abs, data)),
    }


def summarize(rows):
    valid = [r for r in rows if "error" not in r]
    differences = [r for r in valid if "first" in r]
    final = [r for r in valid if "final_difference" in r]
    complete = len(valid) == len(rows)
    return {
        "total": len(rows),
        "paired": len(valid),
        "decisions": sum(r["steps"] for r in valid),
        "native_terminals": sum(r["native_terminal"] for r in valid),
        "local_terminals": sum(r["terminated"] for r in valid),
        "truncated": sum(r["truncated"] for r in valid),
        "matched_steps_and_rewards": sum("first" not in r for r in valid),
        "baseline_only": sum(r.get("diagnostic_baseline_only", False) for r in rows),
        "matched_final_projection": len(valid) - len(final),
        "max_abs_step_errors": {
            field: max((r["errors"].get(field, 0) for r in valid), default=None)
            for field in ("time", "score", "reward")
        },
        "final_mismatch_fields": dict(
            Counter(
                r["final_difference"]["field"].split(".")[0].split("[")[0]
                for r in final
            )
        ),
        "errors": [[r["seed"], r["error"]] for r in rows if "error" in r],
        "first_divergence": min(
            (dict(r["first"], seed=r["seed"]) for r in differences),
            key=lambda x: x["step"],
            default=None,
        ),
        "first_final_difference": dict(
            final[0]["final_difference"], seed=final[0]["seed"]
        )
        if final
        else None,
        "all_steps_matched": complete and not differences,
    }


def evaluate(game, folder):
    path = folder / (game + ".json.gz")
    data = json.loads(gzip.decompress(path.read_bytes()))
    if (data["game"], data["scale"], data["horizon"], data["spec"]["variant"]) != (
        game,
        SCALE,
        HORIZON,
        GAMES[game],
    ):
        raise ValueError("invalid capture settings")
    episodes = data["episodes"]
    check = list(cases(game, data["spec"]))
    if len(check) != len(episodes) or any(
        any(e[k] != v for k, v in case.items()) for case, e in zip(check, episodes)
    ):
        raise ValueError("action or seed inventory changed")
    rows = [replay(game, e) for e in episodes]
    main = rows[:100]
    stats = summarize(main)
    result = {
        "spec": data["spec"],
        "sha256": sha(path),
        "size": data["size"],
        "browser": data["browser"],
        "default": stats,
        "variants": {},
    }
    if stats["paired"] == 100:
        deltas = [(r["local"] - r["reference"]) / SCALE for r in main]
        delta = paired(deltas)
        stats.update(
            return_gap=delta,
            policy_counts=dict(Counter(r["kind"] for r in main)),
            reference_return=mean(r["reference"] for r in main),
            port_return=mean(r["local"] for r in main),
            scripted_seed42_return=main[0]["reference"],
            passes_return_gate=max(map(abs, delta["ci95"])) <= 0.05,
        )
    extra = rows[100:]
    for kind in sorted({r["kind"] for r in extra}):
        group = [r for r in extra if r["kind"] == kind]
        result["variants"][kind] = summarize(group)
    return result, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--game", choices=GAMES, action="append")
    parser.add_argument("--out", type=Path, default=Path("reports/player_long.json"))
    parser.add_argument("--parts", type=Path, default=Path("runs/player_long_parts"))
    parser.add_argument(
        "--assemble",
        action="store_true",
        help="Combine existing per-game results after checking capture digests",
    )
    args = parser.parse_args()
    summary = {
        "scale": SCALE,
        "horizon": HORIZON,
        "abs_tolerance": TOLERANCE,
        "games": {},
    }
    rows = {}
    args.parts.mkdir(exist_ok=True, parents=True)
    for game in args.game or sorted(GAMES):
        part = args.parts / (game + ".json")
        if args.assemble:
            result, rows[game] = json.loads(part.read_text())
            if result["sha256"] != sha(args.folder / (game + ".json.gz")):
                raise ValueError(f"reference changed for {game}")
        else:
            result, rows[game] = evaluate(game, args.folder)
            write(part, [result, rows[game]])
        capture = json.loads(
            gzip.decompress((args.folder / (game + ".json.gz")).read_bytes())
        )
        result["draw_suppression_controls"] = capture.get(
            "suppressed_draws_verified_on", 0
        )
        summary["games"][game] = result
        stats = result["default"]
        print(
            game,
            stats["matched_steps_and_rewards"],
            stats["matched_final_projection"],
            stats.get("return_gap"),
            {
                k: (
                    v["paired"],
                    v["matched_steps_and_rewards"],
                    v["matched_final_projection"],
                )
                for k, v in result["variants"].items()
            },
            flush=True,
        )
    main = [r["default"] for r in summary["games"].values()]
    variants = [
        s
        for r in summary["games"].values()
        for s in r["variants"].values()
        if not s["baseline_only"]
    ]
    diagnostics = [
        s
        for r in summary["games"].values()
        for s in r["variants"].values()
        if s["baseline_only"]
    ]
    counts = (
        "paired",
        "decisions",
        "native_terminals",
        "local_terminals",
        "truncated",
        "matched_steps_and_rewards",
        "matched_final_projection",
    )
    summary["totals"] = {
        name: {key: sum(r[key] for r in group) for key in counts}
        for name, group in [
            ("default", main),
            ("additional", variants),
            ("baseline_diagnostics", diagnostics),
        ]
    }
    summary["passing_return_intervals"] = sum(
        r.get("passes_return_gate", False) for r in main
    )
    write(args.out, summary)
    args.out.with_suffix(".pairs.json.gz").write_bytes(
        gzip.compress(
            json.dumps(
                rows, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode(),
            mtime=0,
        )
    )
    ok = (
        summary["passing_return_intervals"] == len(main)
        and all(
            s["all_steps_matched"] and s["matched_final_projection"] == s["total"]
            for s in [*main, *variants]
        )
        and all(not s["errors"] for s in diagnostics)
    )
    raise SystemExit(int(not ok))


if __name__ == "__main__":
    main()
