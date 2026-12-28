"""Compare matched PPO training pipelines using frozen Kinetix evaluations."""
import math
from pathlib import Path

from playgrad.files import read, sha, write
from scripts.native_ppo_prefix import verify
from scripts.official_dashboard import PPO_TASKS, ppo_task
from scripts.official_nabla import require


def summarize(run, data, receipt):
    """Select using only the training simulator and retain the independent endpoint."""
    rows = run["rows"]
    train = "original" if data["source"] == "original" else "engine"
    require(rows[-1]["u"] == len(data["history"]) and all(
        row[train] and row["original"] for row in rows), "Missing frozen observations")
    # Keep selection independent of the deployment evaluator for a native run.
    peak = max(rows, key=lambda row: row[train]["return"])
    rate = receipt["execution_estimate_usd"] / receipt["seconds"]
    def point(row):
        return dict(update=row["u"], decisions=row["decisions"],
                    trainer_s=row["seconds"], estimated_trainer_usd=row["seconds"]*rate,
                    training=row[train], original=row["original"])
    perfect = [row for row in rows if row["original"]["wins"] == 20]
    sustained = []
    for row in reversed(rows):
        if row["original"]["wins"] < 20:
            break
        sustained.append(row)
    return dict(id=run["id"], compile_s=run["compile"], call_s=run["call"],
                execution_estimate_usd=receipt["execution_estimate_usd"],
                peak=point(peak), last=point(rows[-1]), scheduled_final=None,
                first_perfect=point(perfect[0]) if perfect else None,
                perfect_through_last=point(sustained[-1]) if sustained else None,
                end_streak=len(sustained), saved=len(rows), version=run["jax"])


def comparison(index, root=Path("reports")):
    title, level = PPO_TASKS[index-1]
    native = ppo_task(root, index, single=False)
    require(native and native["control"], "Both verified training paths required")
    original = native["control"]
    runs = [original, native]
    folders = [root/"modal"/r["id"] for r in runs]
    a,b = [verify(p) for p in folders]
    require(a["source"] == "original" and b["source"] == "nablaengine"
            and a["trainer_sha256"] == b["trainer_sha256"]
            and a["argv"] == b["argv"] and a["level"] == b["level"] == level
            and a["schedule_updates"] == b["schedule_updates"] == 81920
            and sha(folders[0]/"effective.json") == sha(folders[1]/"effective.json"),
            "Mismatched experiment")
    same_init = a["checkpoints"][0]["params_sha256"] == b["checkpoints"][0]["params_sha256"]
    left, right = (summarize(r,d,read(p/"receipt.json")) for r,d,p in zip(runs,(a,b),folders,strict=True))
    by_update = {p["u"]:p for p in native["rows"]}
    rows = []
    for x in original["common"]:
        u = x["u"]
        y = by_update[u]
        require(x["decisions"] == y["decisions"], "Different decision counts")
        rows.append(dict(update=u, decisions=x["decisions"], original=x["original"],
                         transferred=y["original"], native=y["engine"],
                         original_s=x["seconds"], native_s=y["seconds"]))
    end = rows[-1]["update"]
    t1,t2 = (d["history"][end-1]["update_seconds_total"] for d in (a,b))
    require(end > 0 and 0 < t1 <= rows[-1]["original_s"] and 0 < t2 <= rows[-1]["native_s"]
            and math.isfinite(t1/t2), "Invalid training times")
    return dict(title=title, level=level, same_initial_parameters=same_init, common=rows,
                jax2d=left, nablaengine=right, synchronized_s=[t1,t2], ratio=t1/t2)


def report(results):
    lines = [
        "# Kinetix PPO across training simulators", "",
        "Both columns use the same [flat, continuous Kinetix PPO recipe](README.md) and the original Jax2D evaluator. "
        "B trains with Jax2D. C trains with stock NablaEngine 1.0.5. Each run is uninterrupted, with seed 0 and one L4. "
        "The comparison uses the last checkpoint that both runs reached. It is independent of reward or success.",
        "",
        "| Task | Shared decisions | B wins | C wins | B return | C return | B update time | C update time | B/C | Identical initial weights |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        x = result["common"][-1]
        t,u = result["synchronized_s"]
        a,b = x["original"],x["transferred"]
        lines.append(f"| {result['title']} | {x['decisions']:,} | {a['wins']}/20 | {b['wins']}/20 | "
                     f"{a['return']:.4f} | {b['return']:.4f} | {t:.2f} s | {u:.2f} s | {result['ratio']:.2f}× | "
                     f"{'Yes' if result['same_initial_parameters'] else 'No'} |")
    lines += ["", "Update time sums synchronized PPO rollout and optimization calls through the shared cutoff. "
              "The ratio includes the different JAX versions (0.9.0 and 0.12.0.1), the simulator and its adapter. "
              "Compilation, model saving and analysis are excluded. All scores measure stochastic first episodes "
              "at one authored start with evaluation seed 1. Adjacent snapshots and scores using this key are correlated. "
              "There is no estimate of variation across training seeds or unseen starts.",
              "", "## Selection and transfer", "",
              "Peak selects the earliest highest mean return in the training simulator, including initialization. "
              "Selection for B reuses the original evaluation and can therefore be optimistic. For C the selection uses only the "
              "training-engine scores. Each pair gives training-side wins followed by original-game wins. "
              "These are aggregate counts, without pairing individual stochastic outcomes. "
              "Last means the final saved readout in that call. All full 81,920-update endpoints are unavailable.",
              "", "| Task | Training | Peak update | Peak wins | Last update | Last wins | First observed 20/20 in Jax2D, decisions / trainer time / USD | Consecutive 20/20 at end |",
              "|---|---|---:|---:|---:|---:|---|---:|"]
    for result in results:
        for backend,label in (("jax2d","B"),("nablaengine","C")):
            d = result[backend]
            first = d["first_perfect"]
            text = "Unobserved" if not first else (
                f"{first['decisions']:,} / {first['trainer_s']:.2f} s / ${first['estimated_trainer_usd']:.4f}")
            def cell(p):
                return f"{p['update']:,} | {p['training']['wins']} → {p['original']['wins']}"
            lines.append(f"| {result['title']} | [{label}](../../results/{d['id']}/original.json) | {cell(d['peak'])} | "
                         f"{cell(d['last'])} | {text} | {d['end_streak']} |")
    lines += ["", "First observed success is limited by the readout cadence. Trainer time includes preceding snapshots "
              "after compilation. The estimate multiplies it by the receipt's function rate. "
              "The [cost ledger](../../../phase2.md) includes startup, failures and separate frozen replays. "
              "Training curves and comparisons at equal decisions are in [the machine-readable summary](comparison.json). "
              "The [NablaPO experiment](../interpretation.md) uses deterministic EMA actions, a different hardware class and its own "
              "release protocol. These measurements cannot rank optimizers.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    out = Path("reports/official/families/ppo")
    results = [comparison(index) for index in range(1, len(PPO_TASKS)+1)]
    write(out/"comparison.json", results)
    (out/"comparison.md").write_text(report(results))
