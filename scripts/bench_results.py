"""Read-only comparison of three public generic bench jobs and their final original DMC scores."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np

from scripts import official_nabla as bench
from scripts.official_nabla import digest, read, require

REPORTS = Path(__file__).resolve().parents[1] / "reports"
OUT = REPORTS / "official/nabla"
JOBS = {
    "bench-swingup-001": ("cartpole-swingup", "Cartpole dense"),
    "bench-sparse-001": ("cartpole-swingup_sparse", "Cartpole sparse"),
    "bench-cheetah-001": ("cheetah-run", "Cheetah run"),
}
PAPER = "https://arxiv.org/html/2611.39503v1"


def check_original(task, original, verified, folder):
    """Bind the ten returns to the same verified final EMA, control scale and normalizer."""
    require(
        original["task"] == task
        and original["versions"] == {"dm-control": "1.0.51", "mujoco": "4.0.0"},
        "wrong DMC evaluator",
    )
    require(
        original["evaluator_sha256"] == bench.SHA[bench.DMC] == digest(bench.ROOT / bench.DMC),
        "wrong scorer",
    )
    returns = original["returns"]
    require(
        original["seed"] == 12345 and len(returns) == original["episodes"] == 10, "DMC sampling"
    )
    require(
        all(map(math.isfinite, returns)) and sum(returns) / len(returns) == original["mean_return"],
        "invalid returns",
    )
    require(
        original["finite_outputs"] == {"act": 10000, "targets": 10000}, "incomplete DMC actions"
    )
    provenance = original["provenance"]
    require(
        provenance["checkpoint_sha256"] == verified["actor_sha256"]
        and provenance["actor"] == "ema"
        and provenance["update"] == verified["updates"]
        and provenance["library_version"] == verified["nablapo"],
        "wrong final actor",
    )
    policy = folder / "policy"
    require(digest(policy / "actor.npz") == provenance["weights_sha256"], "wrong exported weights")
    run = REPORTS / "modal" / folder.name / "bench"
    source = read(run / "policy_spec.json")
    require(
        read(policy / "policy_spec.json") == {**source, "provenance": provenance},
        "policy metadata drift",
    )
    # Compare every element of the released NumPy policy with the archived light checkpoint.
    names = {
        f"net/{i}/{name}": f"actor/['net'][{i}][{j}]"
        for i in range(len(source["network"]["hidden"]) + 1)
        for j, name in enumerate(("w", "b"))
    }
    names.update(
        {f"obs_norm/{name}": f"actor/['obs_norm'][{i}]" for i, name in enumerate(("mean", "var"))}
    )
    with (
        np.load(run / f"ckpt/actor_{verified['updates']:06}.npz") as light,
        np.load(policy / "actor.npz") as actor,
    ):
        require(
            set(actor.files) == set(names) and set(light.files) == {*names.values(), "__meta__"},
            "unexpected actor structure",
        )
        for name, key in names.items():
            require(np.array_equal(actor[name], light[key]), f"export changed {name}")
    return {
        "mean": original["mean_return"],
        "episode_sd": statistics.pstdev(returns),
        "min": min(returns),
        "max": max(returns),
        "finite_outputs": original["finite_outputs"],
        "warnings": original["warnings"],
        "scores_sha256": digest(folder / "original.json"),
        "weights_sha256": provenance["weights_sha256"],
    }


def check_archive(job, task, folder):
    receipt = read(folder / "receipt.json")
    terminal = read(folder / "terminal.json")
    plan = read(folder / "reservation.json")["plan"]
    (spec,) = plan["jobs"]
    require(
        spec["check"] == "bench-official" and spec["task"] == task and spec["engine"] == "control",
        "unexpected launch",
    )
    require(
        receipt["status"] == terminal["status"] == "completed"
        and receipt["returncode"] == terminal["returncode"] == 0
        and not receipt["protocol_violation"]
        and 0 < terminal["elapsed_seconds"] <= receipt["seconds"] <= 600,
        "job incomplete",
    )
    payload = {str(p.relative_to(folder)) for p in (folder / "bench").rglob("*") if p.is_file()}
    require(
        (payload | {"command.json", "evaluation.json", "terminal.json", "worker.log"})
        <= receipt["hashes"].keys(),
        "missing receipt hashes",
    )
    for name, sha in receipt["hashes"].items():
        path = (folder / name).resolve()
        require(
            path.is_relative_to(folder) and digest(path) == sha,
            f"receipt mismatch for {job}/{name}",
        )
    cmd = read(folder / "command.json")
    require(
        cmd[1:]
        == [
            "-m",
            "nablapo.cli.train",
            "/work/upstream/NablaPO/" + bench.CONFIG,
            "--out",
            f"/outputs/{job}/bench",
            *(["--set", f"task.env={task}"] if task != "cheetah-run" else []),
        ],
        "CLI override drift",
    )
    verified = bench.verify_run(task, folder / "bench")
    require(
        verified
        == read(folder / "evaluation.json")
        == read(REPORTS / "official/results" / job / "verified.json"),
        "verification mismatch",
    )
    require(verified["config_sha256"] == plan["files"]["recipe.toml"], "wrong recipe")
    return verified, terminal, receipt


def summarize(job, task, label, reference):
    root = REPORTS / "modal" / job
    run = root / "bench"
    folder = REPORTS / "official/results" / job
    verified, terminal, receipt = check_archive(job, task, root)
    original = check_original(task, read(folder / "original.json"), verified, folder)
    (record,) = bench.jsonl(run / "run.jsonl")
    require(record["gpu"] == "NVIDIA L4" and verified["seed"] == 0, "GPU or seed mismatch")
    history = sorted(
        read(run / "eval_bench_nominal.json")["results"].values(), key=lambda x: x["update"]
    )
    final = history[-1]
    best = max(history, key=lambda x: x["return"])
    logs = bench.jsonl(run / "log.jsonl")
    counts = {}
    with np.load(run / f"ckpt/full_{final['update']:06}.npz") as z:
        for part, steps in (("opt_actor", 0), ("opt_targets", 8), ("opt_critic", 20)):
            observed = {
                int(z[k]) for k in z.files if k.startswith(part + "/") and k.endswith(".count")
            }
            require(observed == {steps * verified["updates"]}, f"optimizer count {part}")
            counts[part] = observed.pop()
    clip = [row for entry in logs for row in entry["clip_stats"]]
    require(
        len(clip) == logs[-1]["update"] + 1 and all(len(c) == 6 for c in clip),
        "incomplete gradient logs",
    )
    worker = (root / "worker.log").read_text()
    compile_s = int(re.search(r"compiled the update in (\d+) s", worker)[1])
    warnings = [
        key
        for key in (
            "DISPLAY environment variable is missing",
            "compiler attribute 'settotalmass' is deprecated",
        )
        if key in worker
    ]
    release = (bench.ROOT / "docs/results/bench/README.md").read_text()
    nominal = re.search(rf"^\| {re.escape(task)} \(seed 0\) \| ([0-9.]+) \|", release, re.MULTILINE)
    preview = reference["preview_original_dmc"][task]
    paper = reference["paper_table_26_manual"][task]
    return {
        "task": task,
        "label": label,
        "job": job,
        "gpu": record["gpu"],
        "training_seed": verified["seed"],
        "updates": verified["updates"],
        "training_transitions": verified["env_steps"],
        "optimizer_counts": counts,
        "checkpoint_sha256": verified["actor_sha256"],
        "config_sha256": verified["config_sha256"],
        "receipt_sha256": digest(root / "receipt.json"),
        "last_log_transitions": logs[-1]["env_steps"],
        "training_warnings": warnings,
        "gradient_updates_logged": len(clip),
        "nonfinite_target_rows_logged": sum(int(c[-1]) for c in clip),
        "seconds": {
            "trainer": final["wall_s"],
            "supervised": terminal["elapsed_seconds"],
            "receipt": receipt["seconds"],
            "update_compilation_rounded": compile_s,
        },
        "transitions_per_second": {
            "trainer": verified["env_steps"] / final["wall_s"],
            "supervised": verified["env_steps"] / terminal["elapsed_seconds"],
        },
        "nominal_final": final,
        "nominal_best": best,
        "nominal_curve": [[x["update"], x["return"]] for x in history],
        "original_final": original,
        "original_minus_nominal": original["mean"] - final["return"],
        "release_nominal_seed0": float(nominal[1]) if nominal else None,
        "converted_preview_original": preview["evaluation"]["mean_return"],
        "preview_training_steps": preview["env_steps"],
        "paper_table_26": paper,
    }


def pair(values):
    mean, sd = values
    return f"{mean} ± {sd}" if sd is not None else str(mean)


def markdown(rows):
    rows = list(rows)
    dense, sparse, _ = rows
    curve = dict(sparse["nominal_curve"])
    trough = min(dense["nominal_curve"], key=lambda r: r[1])
    lines = [
        "# Public NablaPO bench results · training seed 0",
        "",
        "NablaPO 0.1.1 and NablaEngine 1.0.5 completed three generic bench runs on one NVIDIA L4 per job. Each used 24,414 updates × 512 environments × 8 decisions = **99,999,744 training transitions**. Only the task name changed in the resolved configuration. [Machine report](results.json) · [Recipe, versions and source lines](README.md).",
        "",
        "## Last checkpoint and observed peak",
        "",
        "| Task | Nominal final | Best nominal (update) | Original final | Original − nominal | Original range |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        final, best, score = r["nominal_final"], r["nominal_best"], r["original_final"]
        lines.append(
            f"| [{r['label']}](../results/{r['job']}/original.json) | {final['return']:.3f} | {best['return']:.3f} ({best['update']:,}) | {score['mean']:.3f} | {r['original_minus_nominal']:+.3f} | {score['min']:.2f}–{score['max']:.2f} |"
        )
    lines += [
        "",
        "Nominal results average 128 deterministic NablaEngine episodes, seed 1. The best is the maximum of 21 recorded evaluations. Only the final EMA actor at update 24,414 was evaluated in dm_control 1.0.51 with MuJoCo 4.0.0, ten episodes using the [release scorer](../../../upstream/NablaPO/tools/check_bench_policies.py#L19-L33) and reset seeds 12,345,000–12,345,009. Both columns report undiscounted returns. These differences combine simulator, reset population and inference arithmetic. The ranges describe episodes of one policy. They cannot quantify training-seed variation.",
        "",
        "## Published references",
        "",
        "| Task | Paper fixed | Paper tuned | Library nominal | Preview original |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        paper = r["paper_table_26"]
        lines.append(
            f"| {r['label']} | {pair(paper['fixed_mean_sd'])} | {pair(paper['tuned_mean_sd'])} | {r['release_nominal_seed0'] or 'Unreported'} | {r['converted_preview_original']:.2f} |"
        )
    lines += [
        "",
        f"[Paper Tables 3 and 26–28]({PAPER}) report canonical final means across five fixed or three tuned training seeds for these tasks, with standard deviations where given. The DMC sections specify counts. I found no corresponding list of training seed IDs there or in the pinned release. [The library comparison](../../../upstream/NablaPO/docs/results/bench/README.md#L26-L36) explicitly uses seed 0 for dense Cartpole and Cheetah on library 0.1.0.dev0 and engine 1.0.2. Sparse uses the [public default](../../../upstream/NablaPO/src/nablapo/config/sections.py#L10) here. Preview values come from separate converted policies, scored in the originals. Their weights are [marked unpublished](../../../upstream/NablaPO/src/nablapo/data/models.toml#L10).",
        "",
        f"**Sparse Cartpole is a material discrepancy.** All seven nominal checks through update 8,540 were zero. At 9,760 the mean reached {curve[9760]:.2f}, returned to zero at 10,980, rose to {curve[12200]:.2f}, and fell to zero at 13,420 and 14,640. It stayed positive from the 15,860 check onward. Even dense Cartpole fell to {trough[1]:.2f} at {trough[0]:,} before recovering.",
        "",
        "The [release manifest](../../../upstream/NablaPO/configs/MANIFEST.toml#L228-L236) identifies a generic preview recipe. It [samples regression indices throughout the window](../../../upstream/NablaPO/src/nablapo/core/targets.py#L122-L129), resembling the paper’s pwall arm. Table 27 reports zero for both pw and pwall at noise 0.2 on sparse Cartpole. That distinction alone cannot explain the gap. Tuned sparse uses 32 steps, 1,024 environments and noise 0.4. The converted sparse policy records 100,007,936 transitions. The local final actor also scores highly in the original simulator, so the observation extends beyond nominal resets. These data cannot identify a code defect or establish the paper’s seed distribution.",
        "",
        "## Measured training pace",
        "",
        "| Job | Trainer s | Supervised s | Trainer steps/s | Supervised steps/s |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        t, p = r["seconds"], r["transitions_per_second"]
        lines.append(
            f"| [{r['label']}](../../modal/{r['job']}/bench/eval_bench_nominal.json) | {t['trainer']:.2f} | {t['supervised']:.2f} | {p['trainer']:,.0f} | {p['supervised']:,.0f} |"
        )
    lines += [
        "",
        "The [trainer clock](../../../upstream/NablaPO/src/nablapo/core/trainer.py#L593-L610) excludes startup compilation and nominal evaluation. The supervised job includes both and final validation. It excludes advance CPU builds, provisioning and offline DMC scoring. Paper V100 threshold times use a different device and endpoint.",
        "",
        "The final optimizer states confirm 195,312 target regression steps, 488,280 critic steps and zero direct actor steps per run. The trainer logs only through iteration index 24,400, after 24,401 updates. Logged target statistics contain no nonfinite rows through that point. The last 13 updates lack these statistics.",
        "",
        "All three CPU evaluations recorded `overflow encountered in exp`. The [NumPy SiLU](../../../upstream/NablaPO/src/nablapo/policy/load.py#L16) can overflow internally on negative inputs. The warning record does not localize the operation. Each policy produced 10,000 finite actions and 10,000 finite control targets. All training logs warn about the missing display, and Cheetah also reports a deprecated `settotalmass` attribute. The audit verified receipt hashes, resolved configs, full-to-light EMA equality and exact exported parameters. It reused the saved DMC returns.",
        "",
        "Rebuild from the repository root inside the CPU development container with `python -m scripts.bench_results`. Run `pytest -q tests/test_bench_results.py` for the evidence checks.",
        "",
    ]
    return "\n".join(lines)


def generate(out=OUT):
    reference = read(OUT / "audit.json")["references"]
    rows = [summarize(job, task, label, reference) for job, (task, label) in JOBS.items()]
    report = {
        "paper": PAPER,
        "upstream_revision": bench.REVISION,
        "profile": "configs/bench/default.toml",
        "nablapo": bench.VERSION,
        "nablaengine": "1.0.5",
        "training_seeds": [0],
        "nominal_seed": 1,
        "original_versions": {"dm-control": "1.0.51", "mujoco": "4.0.0"},
        "original_seeds": list(range(12345000, 12345010)),
        "runs": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "results.md").write_text(markdown(rows))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    generate(p.parse_args().out)
