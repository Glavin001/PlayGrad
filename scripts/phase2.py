"""Regenerate the GPU journal from returned receipts and independent replays."""
import statistics
import struct
from pathlib import Path
from playgrad.files import read, sha, write

ROOT = Path("reports/modal")
LABELS = ("initial","trained")
RATE = .000206 + 4*.0000131 + 16*.00000222


def native(folder):
    if not (folder/"original.json").exists():
        return None
    rows = read(folder/"original.json")
    if isinstance(rows, dict):
        return {label: rows[label] for label in LABELS}
    scores = {}
    for label in LABELS:
        r = [x for x in rows if x["actor"] == label]
        assert sorted(x["variant"] for x in r) == list(range(33))
        scores[label] = dict(successes=sum(x["success"] for x in r),trials=len(r),
                             canonical=r[0]["success"],average_score=statistics.mean(x["score"] for x in r))
    return scores


def matched_resets(folder):
    """Compare recorded velocities as consumed by float32 physics across hosts."""
    paths = [folder/f"{backend}-{stage}.json" for backend in ("nabla_cuda", "mujoco_cpu", "original")
             for stage in LABELS]
    vectors = [[v for row in read(path) for v in row["v0"]] for path in paths if path.exists()]
    if len(vectors) < 2:
        return None
    errors = [abs(x-y) for vec in vectors[1:] for x,y in zip(vectors[0], vec, strict=True)]
    packed = {struct.pack(f"<{len(v)}f", *v) for v in vectors}
    return dict(sources=len(vectors), coordinates=len(vectors[0]),
                maximum_error=max(errors), identical_float32=len(packed)==1)


def summarize(folder, posted):
    reservation = read(folder/"reservation.json")
    job, = reservation["plan"]["jobs"]
    receipt = read(folder/"receipt.json")
    for name, expected in receipt.get("hashes", {}).items():
        if sha(folder/name) != expected:
            raise ValueError(f"Retrieved artifact changed: {folder/name}")
    cost = posted.get(folder.name,[])
    billed = sum(float(x["cost_usd"]) for x in cost) if cost else None
    row = dict(engine=job["engine"], check=job["check"], status=receipt["status"],
               seconds=receipt.get("seconds"), reservation=reservation["reserved_usd"], posted_usd=billed,
               execution_estimate=receipt.get("execution_estimate_usd"),
               protocol_violation=receipt.get("protocol_violation"), manifest=reservation["plan"]["bundle_sha256"])
    if job["check"]=="edge-probe":
        scenarios=row["edge"]={}
        for path in sorted(folder.glob("*/edge-gpu.json")):
            case=read(path)
            trials=list(case["branches"].values())
            scenarios[path.parent.name]=dict(
                outcomes=sum(x["outcome_correct"] for x in trials),trials=len(trials),
                sensitivities=sum(x["derivative_agrees"] for x in trials),
                permutation=case["permutation"],warnings={k:v for k,v in case["diagnostics"].items()
                    if v and any(tag in k for tag in ("nonfinite","mismatch","overflow","unsupported",
                                                        "singular","nonconv","iteration_limit"))})
    if (folder/"probe.json").exists():
        probe = read(folder/"probe.json")
        row["probe"] = {k:probe.get(k) for k in ("engine","passed","error","contact","smooth","render","build")}
        if "development" in probe:
            dev = probe["development"]
            row["smooth_gate"] = dev["smooth_gate"]
            row["development"] = {key: dev[key] for key in ("scenes","model_signatures","cache_hit",
                                   "actor_input_finite","permutation_passed") if key in dev}
            row["gradients"] = [{k:v for k,v in r.items() if k not in ("gradients","finite_differences")}
                                for r in dev["gradients"]]
    if (folder/"control/eval_bench_nominal.json").exists():
        evals = read(folder/"control/eval_bench_nominal.json")
        row["cheetah"] = [evals["results"][i]["return"] for i in ("0","32")]
    task = folder/"task"
    if job["check"]=="ppo-replay" and row["status"]=="completed":
        row["frozen"] = read(task/"score.json")
    row["native"] = native(task)
    if job["check"] == "family-train" and (task/"training.json").exists():
        row["training"] = read(task/"training.json")
        row["resets"] = matched_resets(task)
        if row["training"].get("uninterrupted") and (task/"original.json").is_file():
            original=read(task/"original.json")
            checkpoints=row["training"]["checkpoints"]
            trace=[]
            for i in checkpoints:
                tag="initial" if i==0 else "trained" if i==checkpoints[-1] else f"update-{i}"
                if original["checkpoints"][tag]!=sha(task/f"ckpt/actor_{i:06d}.npz"):
                    raise ValueError("Original replay used different weights")
                trace.append(dict(update=i,**{k:original[tag][k] for k in (
                    "successes","trials","average_score","hazards","timeouts","mean_control_effort")}))
            row["original_curve"]=trace
    if job["check"] == "family-windows":
        row["windows"]={}
        for level in job["levels"]:
            path=folder/"levels"/level/"windows.json"
            if path.is_file():
                data=read(path)
                if (data["level"]!=level or data["backend"]!="nabla_cuda" or
                        data["arrays_sha256"]!=sha(path.with_name("references.npz"))):
                    raise ValueError("Unverified derivative data")
                row["windows"][level]=data
            elif row["status"]=="completed":
                raise ValueError("Missing derivative data")
    if job["check"] == "family-planar":
        row["planar"] = {}
        for name in job["levels"]:
            path = folder/"levels"/name
            if not (path/"probe.json").is_file():
                row["planar"][name] = dict(completed=False)
                continue
            probe = read(path/"probe.json")
            motion = probe["motion"]
            if (probe["backend"] != "nabla_cuda_planar" or probe["level"] != name or
                    sha(path/"trace.npz") != motion["trace"] or sha(path/"camera.png") != motion["rgb"]):
                raise ValueError("Unverified planar probe")
            rows = probe["derivative"]["rows"]
            stable = [r for r in rows if r["same_event"] and r["same_pairs"]]
            row["planar"][name] = dict(completed=True, device=probe["device"], motion=motion,
                cache_hit=not probe["build"]["built"], seconds=probe["seconds"],
                probes=len(rows), stable=len(stable), diagnostics=probe["diagnostics"],
                disconnected_peak=probe["derivative"]["disconnected_peak"],
                within_one_percent=sum(r["absolute_error"] < .01*abs(r["reverse"]) for r in stable))
    if job["check"] == "family-probe":
        row["levels"] = {}
        for name in job["levels"]:
            source = folder/"levels"/name/"family.json"
            if not source.is_file():
                row["levels"][name] = dict(completed=False, error="No receipt")
                continue
            probe = read(source)
            item = {k:probe.get(k) for k in ("completed","error","build","camera","solver_warnings",
                                             "permutation","sensitivity_checks","sensitivities")}
            item["motion"] = {mode:trace["comparisons"] for mode, trace in probe.get("motion",{}).items()}
            row["levels"][name] = item
    for backend in ("nabla_cuda","mujoco_cpu"):
        if (task/f"{backend}.json").exists():
            evaluation = read(task/f"{backend}.json")
            row[backend] = {k:evaluation[k] for k in LABELS}
    if (task/"log.jsonl").exists():
        log = [__import__("json").loads(s) for s in (task/"log.jsonl").read_text().splitlines()]
        row["peak_jax_gb"] = max(x.get("gpu_mem_gb",{}).get("peak_bytes_in_use",0) for x in log)
        row["backward_calls_logged"] = sum(x.get("physics_diag",{}).get("bwd_calls",0) for x in log)
    if job["check"].startswith(("matched-","native-")) and row["status"]=="completed":
        evaluation = read(folder/"evaluation.json")
        duration = evaluation["learner_process_s"]
        if job["check"].startswith("native-"):
            row["trial"] = evaluation["trial"]
        steps = row.get("trial",{}).get("decisions",8192)
        row.update(steps=steps,process_seconds=duration,decisions_per_second=steps/duration,
                   estimated_process_usd_per_million=RATE*duration*1e6/steps)
    if row.get("trial") or row.get("training",{}).get("uninterrupted"):
        steps = row.get("steps") or row["training"]["transitions"]
        if job["check"] == "native-ppo":
            log = read(task/"metrics.json")
            row["peak_jax_gb"] = max(x["device_peak_bytes"] for x in log)/1e9
        if len(log)<2 or log[-1]["env_steps"] != steps or any(x["update_s"]<=0 for x in log):
            raise ValueError(f"Unreconciled learner log in {folder}")
        row["timing"] = dict(decisions=steps, updates=len(log), first_update_s=log[0]["update_s"],
            later_median_s=statistics.median(x["update_s"] for x in log[1:]),
            later_decisions_s=(steps-log[0]["env_steps"])/sum(x["update_s"] for x in log[1:]),
            function_decisions_s=steps/row["seconds"],
            posted_per_million=billed*1e6/steps if billed is not None else None)
    return row


def main(root=ROOT, out=Path("reports/phase2")):
    import os
    posted = read(root/"billing.json") if (root/"billing.json").is_file() else dict(as_of="pending", hourly_rows={})
    pending = [p.parent.name for p in root.glob("*/reservation.json") if not (p.parent/"receipt.json").is_file()]
    runs = {p.parent.name: summarize(p.parent,posted["hourly_rows"]) for p in
            sorted(root.glob("*/receipt.json"),key=lambda p:read(p.parent/"reservation.json")["time"])}
    if not runs and not pending:
        raise ValueError("No matching Modal runs")
    cost = sum(r["posted_usd"] or 0 for r in runs.values())
    partial = sum(float(row["cost_usd"]) for key, rows in posted.get("partial_hourly_rows", {}).items()
                  if key in runs and runs[key]["posted_usd"] is None for row in rows)
    total = dict(posted_usd=cost, partial_posted_usd=partial, unposted_estimated_execution_usd=sum(r["execution_estimate"] or 0 for r in
                 runs.values() if r["posted_usd"] is None), reserved_usd=sum(
                     r["reservation"] for r in runs.values() if r["posted_usd"] is None) +
                     sum(read(root/name/"reservation.json").get("reserved_usd", 0) for name in pending),
                 protocol_violations=sum(bool(r["protocol_violation"]) for r in runs.values()))
    write(str(out)+".json",dict(as_of=posted["as_of"], runs=runs, totals=total, unresolved=pending))
    lines = ["# NVIDIA validation", "",
             "See the [release experiments](official/README.md) for benchmark results. "
             "The earlier H4, family, critic and dense runs used [exploratory settings](official/legacy/README.md).",
             "", f"Modal posted ${cost:.5f} through the last complete billing intervals available at {posted['as_of']}.",
             (f"Newer executions add approximately ${total['unposted_estimated_execution_usd']:.5f} before startup, build and idle time."
              if any(r["posted_usd"] is None for r in runs.values()) else f"All {len(runs)} receipts have posted charges."),
             *([f"Of those newer runs, ${partial:.5f} has posted in partial intervals. "
                "The estimate covers these intervals already."] if partial else []),
             f"Outstanding reservations total ${total['reserved_usd']:.2f}. The launcher holds $1 per unsettled attempt "
             "and a separate $0.05 margin per settled attempt against the $30 ceiling. These holds are not charges.",
             "", "| Attempt | Check | Status | Function s | Posted USD |", "|---|---|---|---:|---:|"]
    for name, row in runs.items():
        seconds = "%.2f"%row["seconds"] if row.get("seconds") else "—"
        billed = "%.5f"%row["posted_usd"] if row["posted_usd"] is not None else "pending"
        lines.append(f"| [{name}](modal/{name}/receipt.json) | {row['check']} | {row['status']} | {seconds} | {billed} |")
    for name in pending:
        lines.append(f"| {name} | pending | unresolved | — | pending |")
    lines += ["","## Exploratory h4 checkpoint scoring","", "Each pair shows successful episodes before and after training. The same 33 cases include the named level and 32 initial goal placements.",
              "Actors see relative pose and velocity at each decision. All scores use hard contact events.",
              "The first three 64-update pilots trained on alignment. At update 32 the NablaPO and SHAC restore restarted worlds while PPO restored live trajectories. These development pilots do not isolate optimizer effects.",
              "", "| Attempt | Engine | CPU MuJoCo | Original Jax2D |", "|---|---:|---:|---:|"]
    def show(record, k):
        if not record.get(k):
            return "—"
        return " → ".join(str(record[k][label]["successes"]) for label in LABELS)

    for name, row in runs.items():
        if not row["check"].startswith("family-") and (row.get("native") or row.get("nabla_cuda")):
            lines.append(f"| {name} | {show(row, 'nabla_cuda')} | {show(row, 'mujoco_cpu')} | {show(row, 'native')} |")
    if any("trial" in row for row in runs.values()):
        lines += ["", "## Uninterrupted native-reward pilots", "",
                  "All runs use the same observation, architecture, noise and native reward. Exposure includes decisions 1–26 in every episode.",
                  "", "| Attempt | Seed | Steps | Starts | Early decisions | Learner process s | Engine wins /33 | Original wins /33 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, row in runs.items():
            if "trial" not in row:
                continue
            t = row["trial"]
            lines.append(f"| {name} | {t['seed']} | {row['steps']} | {t['episodes_started']} | {t['early_decisions']} | "
                         f"{row['process_seconds']:.2f} | {show(row,'nabla_cuda')} | {show(row,'native')} |")
    if any("timing" in row for row in runs.values()):
        lines += ["", "## Native training cost and throughput", "",
                  "Function throughput includes worker setup and endpoint scoring. Later throughput uses logged update durations after the first update. "
                  "The first update includes compilation work. The trainers differ in which setup costs precede that update. "
                  "Memory is the sampled JAX allocator peak in decimal GB. Posted cost per million scales each complete app charge by its training decisions, including overhead.",
                  "", "| Attempt | Decisions | First update s | Later median ms | Later decisions/s | Function decisions/s | JAX GB | Posted USD per million |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, row in runs.items():
            t=row.get("timing")
            if not t:
                continue
            price="pending" if t["posted_per_million"] is None else f"{t['posted_per_million']:.3f}"
            lines.append(f"| {name} | {t['decisions']:,} | {t['first_update_s']:.3f} | {1000*t['later_median_s']:.2f} | "
                         f"{t['later_decisions_s']:,.0f} | {t['function_decisions_s']:,.0f} | {row['peak_jax_gb']:.2f} | {price} |")
        lines += ["", "Use 32 worlds to reproduce these small pilots. The best throughput batch size remains unmeasured. "
                  "The h4 development replay used 100 reset variations on one compiled model. It leaves cold compilation across different topologies untested on NVIDIA."]
    lines += ["", "## Multibody checks", "",
              "The two short replays use idle and mixed controls. Each motion column shows the largest normalized p95 across both replays and four fields.",
              "The sensitivity count compares a one-decision velocity derivative with stable centered differences for each binding. Warnings, disconnected inputs and negligible responses can also fail the gate.",
              "", "| Model | Cache hit | Batch permutation | RGB frames | CPU p95 | Jax2D p95 | Gradients | Sensitivity pass | Jax2D p95 ≤5% |",
              "|---|---|---|---:|---:|---:|---:|---|---|"]
    for name, row in runs.items():
        for model, item in row.get("levels", {}).items():
            path = f"modal/{name}/levels/{model}"
            if not item["completed"]:
                lines.append(f"| {model} | — | — | — | — | — | — | incomplete | — |")
                continue
            p95 = {backend:max(max(r[backend]["p95"].values()) for r in item["motion"].values())
                   for backend in next(iter(item["motion"].values()))}
            grads = item["sensitivities"]
            agree = sum(r["agrees"] for r in grads)
            lines.append(f"| [{model}]({path}/family.json) | {not item['build']['built']} | {item['permutation']} | "
                         f"[{item['camera']['frames']}]({path}/mixed.png) | {p95['mujoco']:.3%} | "
                         f"{p95['jax2d']:.3%} | {agree}/{len(grads)} | {item['sensitivity_checks']} | "
                         f"{'yes' if p95['jax2d'] <= .05 else 'outside'} |")
    if any(r.get("planar") for r in runs.values()):
        lines += ["", "## Coupled planar diagnostics", "",
                  "NablaEngine handles free dynamics and rays. JAX handles the planar contact and joint impulses. "
                  "Motion columns show maximum absolute errors against CPU MuJoCo with the same constraints. "
                  "Each derivative projects one decision's velocity. Matching pairs can still hide changes of friction mode.",
                  "", "| Model | Cache hit | RGB | Pose error | Velocity error | Event misses | Reverse within 1% |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for name, row in runs.items():
            for model, item in row.get("planar", {}).items():
                if not item["completed"]:
                    lines.append(f"| {model} | — | — | — | — | — | incomplete |")
                    continue
                path = f"modal/{name}/levels/{model}"
                m = item["motion"]
                lines.append(f"| [{model}]({path}/probe.json) | {item['cache_hit']} | [Frames]({path}/camera.png) | "
                             f"{m['peak']['q']:.3g} | {m['peak']['v']:.3g} | {m['event_misses']} | "
                             f"{item['within_one_percent']}/{item['probes']} |")
    lines += ["", "## Multibody checkpoint scoring", "",
              "The first arm and car pilots used a progress and closing-speed surrogate. Each actor runs the canonical level and 32 held-out velocity variants. Values count successes out of 33. The linked reports separate timeouts, hazards and rewards.",
              "", "| Run | Model | Objective | Engine | CPU MuJoCo | Original Jax2D |", "|---|---|---|---:|---:|---:|"]
    for name, row in runs.items():
        if row.get("training"):
            lines.append(f"| [{name}](modal/{name}/task/training.json) | {row['training']['level']} | "
                         f"{'native' if row['training']['objective']=='kinetix_native' else 'progress'} | "
                         f"{show(row, 'nabla_cuda')} | {show(row, 'mujoco_cpu')} | {show(row, 'native')} |")
            resets = row["resets"]
            if resets and not resets["identical_float32"]:
                raise ValueError(f"Unmatched float32 evaluation resets: {name}")
    for name,row in runs.items():
        if not row.get("original_curve"):
            continue
        lines += ["",f"### {name}","",
            f"{row['training']['episode_starts']} episode starts during uninterrupted training. "
            "Effort sums squared controls over each episode and averages over all 33 starts in Jax2D.",
            "", "| Update | Wins | Hazards | Timeouts | Mean score | Effort |","|---:|---:|---:|---:|---:|---:|"]
        for entry in row["original_curve"]:
            lines.append("| {update} | {successes} | {hazards} | {timeouts} | {average_score:.4f} | {mean_control_effort:.3f} |".format(**entry))
    for name,row in runs.items():
        if not row.get("edge"):
            continue
        lines+=["", "## Ball and edge", "",
                "Each row contains stationary, weak, strong and reverse pushes. The sensitivity measurement is signed distance to the ledge at decision 24. A branch can pass the outcome check while failing the derivative check.",
                "", "| Start and friction | Outcomes | Sensitivities | Batch permutation | Warnings | RGB |",
                "|---|---:|---:|---|---|---|"]
        for case,r in row["edge"].items():
            link=f"modal/{name}/{case}"
            lines.append(f"| [{case}]({link}/edge-gpu.json) | {r['outcomes']}/{r['trials']} | "
                         f"{r['sensitivities']}/{r['trials']} | {r['permutation']} | {len(r['warnings'])} | [View]({link}/frames.png) |")
    window_runs = [(name, row) for name, row in runs.items() if row.get("windows")]
    if window_runs:
        lines += ["", "## Multi-step physical gradients","",
            "The [aggregate table](windows/device.md) separates numerical agreement from a nonzero response. "
            "Each entry counts stable reference agreement out of 100 independent interior control sequences. "
            "Columns report horizons of 1, 4, 8 and 16 decisions. Each length uses the widest adjacent stable pair of perturbations. "
            "A change in contact pair signature or event excludes that scale. The switch count includes all sequences with a change at any scale. "
            "The native reward is zero on the first decision without a terminal event, so numerical agreement there can reflect a disconnected signal.",
            "", "| Model | Binding | Measurement | Within tolerance | Nonzero adjoint | Switches | Solver warnings |",
            "|---|---:|---|---|---|---|---:|"]
    for name, row in window_runs:
        for level,series in row["windows"].items():
            cases=series["windows"]
            for channel in cases["native_score_1"]["by_binding"]:
                for metric in ("selected_velocity","native_score"):
                    groups=[cases[f"{metric}_{h}"]["by_binding"][channel] for h in (1,4,8,16)]
                    values=[" / ".join(str(g[key]) for g in groups) for key in ("agreement","nonzero","switches")]
                    lines.append(f"| [{level}](modal/{name}/levels/{level}/windows.json) | {channel} | "
                                 +metric.replace("_"," ")+" | "+" | ".join(values)+f" | {len(series['warnings'])} |")
    for name,row in runs.items():
        if "frozen" in row:
            policy=row["frozen"]
            lines += ["", "## Original PPO on NablaEngine", "",
                      f"The [frozen Kinetix PPO checkpoint](modal/{name}/task/score.json) won "
                      f"{policy['wins']}/{policy['attempts']} at a mean {policy['mean_length']:.2f} decisions per episode. "
                      "These trials use the original transformer, native entity observations and multi-discrete actions."]
    if all(f"h4-control-00{i}" in runs for i in range(1,5)):
        lines += ["","## Control recovery","",
              "The first attempt stopped during loading of cuSPARSE. The launcher now puts the locked CUDA wheels first in the library path.",
              "The second saved all 32 cheetah updates. The upstream evaluation driver expected a motion library and an encoder-decoder actor.",
              "The third used the saved MLP spec and the upstream benchmark evaluator. Mean return went from 0.12 to 40.60 over 128 episodes. This was an integration check on 131,072 training decisions. The separate ten-episode dm_control replay is recorded in dmc-cheetah.json. Published-score reproduction requires a much larger training budget.",
              "The h4 actuator derivative was −0.0083333 versus −0.0083447 by centered differences. The target contact occurred at decision 26.",
              "After one real learner update, scoring tried to read the upstream inventory. The fourth attempt scored those exact weights with only the packaged scene.",
              "", "Timing and per-horizon evidence are in [phase2.json](phase2.json). Process throughput includes Python startup, compilation and checkpoint handling.",
              "The comparison uses one seed and a small generated task. It cannot establish superiority or transfer."]
    links = os.path.relpath(root, out.parent)
    body = "\n".join(lines).replace("](modal/", f"]({links}/").replace("](phase2.json)", f"]({out.name}.json)")
    Path(str(out)+".md").write_text(body+"\n")
    return not pending and not total["protocol_violations"]


if __name__ == "__main__":
    main()
