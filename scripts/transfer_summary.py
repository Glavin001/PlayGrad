"""Render the cross-simulator comparison using verified results and cost receipts."""
from pathlib import Path
from statistics import mean, stdev

from playgrad.files import read, sha
from scripts.official_dashboard import LOCOMOTION, cartpole_ppo
from scripts.official_nabla import require


def matched_ppo(root):
    data = cartpole_ppo(root)
    if not data:
        return []
    summary = [
        "### Same Cartpole start and continuous controls",
        "",
        "The [longer native run](ppo/prefix.md) reached 99,876,864 decisions on L4. Each saved policy from update 64 onward won 20/20 in original Jax2D. The mean synchronized update took 0.261 s, which projects to 5.94 hours for 81,920 updates before overhead. This replaces the first-update estimate above.",
        "",
    ]
    control = data["control"]
    if not control:
        return summary
    a, b = control["id"], data["id"]
    runs = root/"modal"
    x, y = (read(runs/key/"update.json") for key in (a,b))
    require(x["trainer_sha256"] == y["trainer_sha256"] and x["argv"] == y["argv"],
            "Unmatched training sources")
    same = x["checkpoints"][0]["params_sha256"] == y["checkpoints"][0]["params_sha256"]
    status = "different" if not same else "identical"
    common = control["common"]
    end = common[-1]["u"]
    rows = {p["u"]:p for p in data["rows"]}
    t1, t2 = (z["history"][end-1]["update_seconds_total"] for z in (x,y))
    summary += [
        f"Both training runs use the same Kinetix PPO trainer, resolved settings, seed and GPU model. Initial parameter files are {status}. "
        f"The original run saved through update {end:,}. The columns below use only common checkpoints, with 20 independent stochastic attempts per actor in the same CPU Jax2D evaluator. The evaluation key is reused. Scores across snapshots are correlated.",
        "",
        f"[B · Jax2D training](../results/{a}/original.json) · [C · NablaEngine training](../results/{b}/original.json) · [Protocol](ppo/README.md)",
        "",
        "| Decisions | B wins | C wins | B mean return | C mean return | B trainer s | C trainer s |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for left in common:
        right = rows[left["u"]]
        l, r = left["original"], right["original"]
        summary.append(f"| {left['decisions']:,} | {l['wins']} | {r['wins']} | {l['return']:.4f} | {r['return']:.4f} | "
                       f"{left['seconds']:.2f} | {right['seconds']:.2f} |")
    summary.extend(["", f"Through the common cutoff, synchronized updates took {t1:.2f} s for B and {t2:.2f} s for C. "
                    f"The B/C time ratio was {t1/t2:.2f}. The table includes snapshot overhead after compilation. "
                    f"The complete calls used {control['call']:.2f} and {data['call']:.2f} s, respectively, including work beyond the common cutoff if any. "
                    f"JAX versions ({x['jax']} and {y['jax']}) and the physics implementations differ. This comparison measures the two training pipelines. "
                    "Neither completed the 10.74B-decision schedule.", ""])
    return summary


def build(root=Path("reports")):
    official = root / "official"
    results = official / "results"
    lines = [
        "# Transfer between simulators",
        "",
        "The primary test trains in stock NablaEngine 1.0.5 and runs the same frozen policy with fresh observations in original Kinetix/Jax2D. Neither simulator is physical ground truth. This experiment provides no sim-to-real evidence.",
        "",
        "## A · Control benchmarks",
        "",
        "The [initial three dm_control runs](../nabla/results.md) and the following runs use the public generic learner, seed 0, 24,414 updates and 99,999,744 decisions each. [Brax requires a metadata compatibility fix](bench/README.md). The nominal mean uses the release evaluator in the training simulator. The original mean and sample standard deviation cover ten episodes of the final EMA actor, with the upstream evaluation seed. This spread measures variation across evaluations of one actor. The preview column refers to different released policies.",
        "",
        "| Control | Nominal | Original mean ± SD | Preview | GPU function seconds | Estimated USD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    transfer = []
    for path in sorted(results.iterdir()):
        if not (path/"verified.json").is_file():
            if (path/"transfer-gap.json").is_file():
                transfer.append(path)
            continue
        audit = read(path/"verified.json")
        task = audit["task"]
        name = path.name
        receipt = read(root/"modal"/name/"receipt.json")
        if (path/"transfer-gap.json").is_file():
            transfer.append(path)
        if task not in LOCOMOTION or not (path/"original.json").is_file():
            continue
        orig = read(path/"original.json")
        require(orig["provenance"]["checkpoint_sha256"] == audit["actor_sha256"] and
                len(orig["returns"]) == 10 and audit["updates"] == 24414 and audit["seed"] == 0,
                "unverified original evaluation")
        preview = LOCOMOTION[task][1]
        lines.append(f"| [{task}](../results/{name}/original.json) | {audit['nominal_final']['return']:.2f} | "
                     f"{mean(orig['returns']):.2f} ± {stdev(orig['returns']):.2f} | {preview or '—'} | "
                     f"{receipt['seconds']:.1f} | {receipt['execution_estimate_usd']:.4f} |")
    lines.extend([
        "",
        "## B and C · Original PPO and the simulator substitution",
        "",
        "The [single-level recipe](ppo/README.md) uses the authors’ 2,048 × 64 rollout. The [native interface audit](bridge/README.md) checks fields, initialization, masks and reward semantics. See the [CPU protocol](ppo/first-update.md) for the differences between the entity and flat policies.",
        "",
        "| Cartpole profile | Compile | First update | Original wins before → after | Projected full schedule |",
        "|---|---:|---:|---:|---:|",
    ])
    gpu = "kinetix-ppo-first-002"
    for profile, label, device in [("upstream", "Entity Jax2D", "CPU"), ("matched", "Flat Jax2D", "CPU"),
                                   ("matched", "Flat NablaEngine", "L4")]:
        cpu = device == "CPU"
        relative = f"ppo/first-{profile}" if cpu else f"../results/{gpu}"
        directory = official/"families"/relative
        update = (directory if cpu else root/"modal"/gpu)/"update.json"
        run, score = read(update), read(directory/"original.json")
        require(score["update_sha256"] == sha(update) and run["profile"] == score["profile"] == profile
                and score["source"] == ("original" if cpu else "nablaengine")
                and score["level"] == run["level"] == "l/h4_cartpole"
                and score["attempts"] == 20 and run["schedule_updates"] == 81920
                and [x["decisions"] for x in score["checkpoints"]] == [0, 131072]
                and [x["sha256"] for x in score["checkpoints"]] ==
                    [x["params_sha256"] for x in run["checkpoints"]], "wrong first-update evidence")
        initial, trained = score["checkpoints"]
        seconds = run["step_seconds"] * run["schedule_updates"]
        scale = f"{seconds/86400:.1f} days"
        if not cpu:
            receipt = read(root/"modal"/gpu/"receipt.json")
            require(receipt["gpu"] == device and receipt["hashes"]["update.json"] == sha(update), "wrong GPU")
            cost = seconds * receipt["execution_estimate_usd"] / receipt["seconds"]
            scale = f"{seconds/3600:.2f} hours · ${cost:.2f}"
        lines.append(f"| [{label} ({device})]({relative}/original.json) | {run['compile_seconds']:.2f} s | "
                     f"{run['step_seconds']:.3f} s | {initial['wins']}/20 → {trained['wins']}/20 | {scale} |")
    lines.extend([
        "",
        "The projection multiplies one synchronized update by 81,920. It excludes startup, compilation, logging, checkpointing and evaluation. Even the L4 projection exceeds the ten-minute job limit. Hardware, simulator and JAX version differ. A single update cannot establish policy quality or isolate the effect of the simulator.",
        "",
        *matched_ppo(root),
        "## D · Frozen Kinetix specialists",
        "",
        "Each row links to the full learning curve. For every trained EMA snapshot, both deployments start on the one authored reset, with the same weights, observation normalization and bounded action mapping. The actor receives observations from its own simulator throughout. Peak is the earliest highest nominal training-side return, selected before observing Jax2D. Final always means the last scheduled update. Each outcome column lists NablaEngine then Jax2D.",
        "",
        "| Scene | Selected update | Selected outcomes | Selected scores | Final or last update | Outcomes | Scores | GPU seconds | Est. USD |",
        "|---|---:|---|---:|---|---|---:|---:|---:|",
    ])
    pairs = []
    for path in transfer:
        data = read(path/"transfer-gap.json")
        a, b = data["peak"], data["final"] or data["last_saved"]
        name = path.name
        require(a["update"] == data["selection"]["peak"] and b["update"] == (data["selection"]["final"] or data["selection"]["last_saved"]) and
                data["n"] == sum(data["paired"].values()) == len(data["curve"])-1, "wrong checkpoint set")
        def format_row(row):
            return (f"{row['engine']} / {row['original']} | "
                    f"{row['engine_score']:.4f} / {row['original_score']:.4f}")
        last = ("Final" if data["final"] else "Unfinished · last") + f" {b['update']} | {format_row(b)}"
        lines.append(f"| [{data['task']}](../results/{name}/transfer-gap.json) | {a['update']} | "
                     f"{format_row(a)} | {last} | {data['function_s']:.1f} | {data['function_estimate_usd']:.4f} |")
        counts = data["paired"]
        first = data["first_joint_goal"]
        target = "—" if not first else (
            f"{first['decisions']:,} / {first['wall_s']:.2f} s / ${first['training_estimate_usd']:.4f}")
        contacts = official/"families/contacts"/(name+".json")
        contact = "pending"
        if contacts.is_file():
            motion = read(contacts)["summary"]
            contact = f"[{motion['decision_agreement']:.1%} of {motion['common_decisions']:,}](contacts/{name}.json)"
        pairs.append(f"| {data['task']} | {counts['both']} | {counts['lost']} | {counts['gained']} | "
                     f"{counts['neither']} | {data['mean_score_gap']:+.4f} | {contact} | {target} |")
    lines.extend([
        "",
        "The counts below exclude initialization. Lost means a win only on the training engine. Gained means a win only in original Kinetix. Gap is the mean original score minus the deployment score on the training engine. Contact agreement covers the shared prefix of all available pairs, including initialization. It tests whether any eligible contact occurred during the decision. It cannot establish identical contact pairs, forces or substep timing.",
        "",
        "| Scene | Joint wins | Lost | Gained | Neither | Gap | Contact agreement | First joint win by steps / time / cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *pairs,
        "",
        "Trained snapshots are correlated. Timed-out runs report the last saved outcome in place of final scores. Their cost column covers training only. The separately recorded inference call is listed in the linked JSON. Each uses a single training seed and reset. They are insufficient to estimate uncertainty across seeds or starts. The first joint win marks the earliest saved checkpoint, with elapsed trainer time and estimated compute cost up to that point. Total function costs include setup and postflight. [The receipt journal](../../phase2.md) separates estimates from posted charges and includes failed calls. CPU work has no Modal charge.",
        "",
        "## Recheck the evidence",
        "",
        "Use `bash scripts/transfer-score.sh <run-id>` for the original evaluation. To reproduce the independent pose and contact audit in the reference Linux environment, run `PYTHONPATH=/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src .venv-kinetix/bin/python -m scripts.family_contacts <run-id> --archive`. Regenerate this table with `python -m scripts.transfer_summary` in the dev container.",
    ])
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    Path("reports/official/families/README.md").write_text(build())
