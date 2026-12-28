"""Combine per-task evidence. A measured diagnostic never implies qualification."""
from collections import Counter
from pathlib import Path

from .files import read, sha, write


def inventory_rows(locked):
    return {**{"kinetix/"+k: "named" for k in locked["kinetix"]},
            **{"kinetix/"+k.removesuffix(".json"): "extra" for k in locked["extra"]},
            **{"player1/"+v["game_id"]: v["variant"] for v in locked["player1"]}}


def gpu_rows(root):
    from scripts.phase2 import summarize
    evidence = {}
    for folder in sorted(root.glob("*/receipt.json")):
        folder = folder.parent
        item = summarize(folder, {})
        if item["status"] != "completed" or item["protocol_violation"]:
            continue
        if item["check"] == "family-probe":
            for name, probe in item["levels"].items():
                if probe["completed"]:
                    evidence.setdefault(name, {})["probe"] = dict(
                        run=folder.name, gradient_check=probe["sensitivity_checks"],
                        permutation=probe["permutation"], solver_warnings=probe["solver_warnings"],
                        rgb_frames=probe["camera"]["frames"], cache_hit=not probe["build"]["built"])
        if item["check"] == "integration-smoke" and item.get("smooth_gate") and item["engine"] == "candidate":
            probe = item["probe"]
            thrust = evidence.setdefault("s/h4_thrust_aim", {})
            thrust["integration_probe"] = dict(
                run=folder.name, gradient_check=item["smooth_gate"], rgb=probe["render"]["status"],
                contact=probe["contact"]["event"])
            thrust.setdefault("probe", thrust["integration_probe"])
        if item["check"].startswith("native-"):
            pilots=evidence.setdefault("s/h4_thrust_aim", {}).setdefault("native_pilots", {})
            pilots[folder.name] = dict(trial=item["trial"],original=item.get("native"),
                                       gpu=item.get("nabla_cuda"),cpu=item.get("mujoco_cpu"))
        if item["check"]=="family-windows":
            for level,record in item["windows"].items():
                evidence.setdefault(level,{})["windows"]=dict(run=folder.name, **record)
        if item["check"]=="family-train" and item["training"]["objective"]=="kinetix_native":
            pilots=evidence.setdefault(item["training"]["level"],{}).setdefault("native_pilots",{})
            pilots[folder.name]=dict(trial=item["training"],original=item.get("native"),
                                     gpu=item.get("nabla_cuda"),cpu=item.get("mujoco_cpu"))
            continue
        if item["check"] in ("matched-nablapo", "family-train"):
            name = item["training"]["level"] if "training" in item else "s/h4_thrust_aim"
            entry = evidence.setdefault(name, {})
            entry["training"] = dict(run=folder.name, steps=item.get("steps") or item["training"]["transitions"],
                native=item.get("native"), gpu=item.get("nabla_cuda"), cpu=item.get("mujoco_cpu"))
    return evidence


def assemble(root=Path("reports")):
    locked = read("locks/inventory.json")
    ids = inventory_rows(locked)
    sources = {}
    def load(name):
        p = root/(name+".json")
        if not p.is_file():
            return {}
        sources[name] = sha(p)
        return read(p)

    local = load("phase1").get("tasks", {})
    soak = load("soak").get("suites", {})
    player_long = load("player_long").get("games", {})
    player = load("player_matrix").get("tasks", {})
    short = load("kinetix_matrix").get("levels", {})
    long = load("kinetix_matrix_long").get("levels", {})
    refinements = load("refined/summary").get("levels", {})
    models = load("families").get("levels", {})
    probes = gpu_rows(root/"modal")
    fresh = {entry["run"]:entry["curve"] for entry in load("native-results")}
    symbols = load("symbolic").get("levels", {})
    player_controls = load("player-gradients").get("native", {})
    level_actors = load("level-epochs/evaluation").get("levels", {})
    player_actor = load("player-epoch/evaluation")
    closed_loop = load("level-epochs/original").get("levels", {})
    references = load("windows/inventory").get("files", {})
    builds = load("compiled-models").get("levels", {})
    def checked_actor(relative, expected):
        path = root / relative
        if not expected or not path.is_file() or sha(path) != expected:
            return None
        return dict(path=str(relative), sha256=expected)
    rows = {}
    for task, variant in sorted(ids.items()):
        suite, name = task.split("/", 1)
        replay = soak.get(suite, {}).get("replay", {}).get(task, {})
        initial = local.get(task, {})
        row = rows[task] = dict(variant=variant, backend=replay.get("backend"),
            playable=initial.get("playable", False), reference=initial.get("reference_passed", False),
            snapshots=len(replay.get("forks", [])), replay=replay.get("status") == "passed")
        row["spec_version"] = 1
        row["recipe"] = f"./gamebench train --task {task} --method ppo --seed 42103 --out runs/{task}"
        if suite == "kinetix":
            session = level_actors.get(task, {})
            pilot = checked_actor(f"level-epochs/{task}/ckpt/actor_000008.npz", session.get("actor_sha256"))
            row.update(cpu_actor=pilot, cpu_steps=session.get("training_decisions"),
                       build=builds.get(name), symbolic_reset=symbols.get(name,{}).get("passed"),
                       source=f"upstream/Kinetix/kinetix/levels/{name}.json", license="notices/Kinetix.txt",
                       observations=["pixels","symbolic_entity","symbolic_flat","symbolic_flat_padded"],
                       actions=["continuous","discrete","multi_discrete"], original_actor_check=closed_loop.get(task))
            panel = short.get(name, {})
            model = models.get(name, {})
            path = f"windows/{name}/windows.json"
            if name in references and (root/path).is_file() and sha(root/path)==references[name]:
                from scripts.window_inventory import verify
                values = read(root/path)
                verify(values, name, model)
                row["cpu_fd"] = dict(path=path, sha256=references[name], backend=values["backend"],
                                     directions=values["n"], horizons=values["horizons"],
                                     objectives=["selected_velocity", "native_score"], adjoint=False)
            outcome = long.get(name, {})
            if name in refinements:
                row["follow_up"] = refinements[name]
            row.update(probes.get(name, {}))
            for run, trial in row.get("native_pilots",{}).items():
                if run in fresh:
                    trial["fresh"] = {"initial":fresh[run][0]["fresh"], "trained":fresh[run][-1]["fresh"]}
            row.update(source_sha256=locked["level_files"].get(name+".json"),
                       manifest=model.get("manifest_sha256"), signature=model.get("library_signature"),
                       bindings=model.get("active"), controls=panel.get("controls"),
                       reset=panel.get("reset"), restores=panel.get("restores"),
                       smooth=panel.get("smooth"), contact=panel.get("contact"),
                       long={k:outcome[k] for k in ("status","original","port","paired_95","shared_successes")
                             if k in outcome})
        else:
            data = player.get(task, {})
            spec = player_controls.get(name, {})
            pilot = None
            if task in player_actor.get("tasks", []):
                relative = "ckpt/actor_000008.npz"
                pilot = checked_actor("player-epoch/"+relative, player_actor["artifact_sha256"].get(relative))
            score = player_actor.get("evaluation", {}).get(task, {})
            row.update(cpu_actor=pilot, cpu_steps=player_actor.get("training",{}).get(task,{}).get("decisions"),
                       source="upstream/Player-1/player1/gym/collection.json", license="notices/Player-1-sources.md",
                       observations=["pixels","state"], actions=spec.get("controls"), derivatives=spec,
                       cpu_returns={k:v.get("mean_return") for k,v in score.items()})
            row.update(episodes=player_long.get(name,{}).get("default",{}),
                       short_passed=data.get("passed"), short_total=data.get("total"),
                       decisions=data.get("steps"), reference_sha256=data.get("reference_sha256"))
    count = Counter({key: sum(bool(r.get(key)) for r in rows.values())
                     for key in ("playable","reference","replay","probe","training","cpu_actor","symbolic_reset","cpu_fd","windows")})
    count["compiled"] = sum(bool((r.get("build") or {}).get("complete")) for r in rows.values())
    count["snapshots"] = sum(r["snapshots"] for r in rows.values())
    count["kinetix_long"] = sum(bool(r.get("long")) for r in rows.values())
    count["player_short"] = sum(r.get("short_passed") == r.get("short_total") == 32 for r in rows.values())
    count["player_long"] = sum(r.get("episodes",{}).get("matched_steps_and_rewards")==100 for r in rows.values())
    return dict(tasks=rows, sources=sources, inventory_sha256=sha("locks/inventory.json"),
                count=dict(count), missing_local=sorted(set(ids)-set(local)), unexpected_local=sorted(set(local)-set(ids)))


def write_report(out, root=Path("reports")):
    report = assemble(root)
    rows, counts = report["tasks"], report["count"]
    lines = ["# PlayGrad evidence by task", "",
             f"{counts['playable']}/{len(rows)} playable. {counts['snapshots']} replayed CPU snapshots. "
             f"{counts['probe']} distinct Kinetix levels exercised on NVIDIA. "
             f"{counts['training']} levels with physical NablaPO training.",
             "", f"{counts['cpu_actor']} tasks have hash-verified local PPO actors. "
             f"{counts['compiled']} Linux x86 models were compiled locally. "
             f"{counts['symbolic_reset']} Kinetix resets matched the native symbolic fields. "
             f"{counts['cpu_fd']} Kinetix levels have [CPU finite differences](windows/README.md) and "
             f"{counts['windows']} have four-horizon NVIDIA adjoint checks. "
             "The JSON includes a training command and checkpoint path per ID.",
             "", "Kinetix short columns show the two motion gates. A dash means no measurement. "
             "Long columns count successful scripted episodes out of 100. Shared counts require the same control script to succeed in both engines. "
             "The last two columns show original-runtime wins before and after GPU NablaPO training. "
             "They separate earlier surrogate pilots (33 starts) from uninterrupted native training (32 for h4, 33 for each motor task). "
             "See the [follow-up estimates](refined/README.md) for larger samples on the nine uncertain levels. The original panel is preserved below. "
             "A passing probe alone cannot establish long-horizon fidelity or release qualification.", "",
             "| Kinetix level | Smooth | Contact | Original | CPU | Shared | Paired result | GPU probe | Surrogate | Native |",
             "|---|---|---|---:|---:|---:|---|---|---|---|"]
    def gate(obj):
        return "—" if not obj else "pass" if obj["passed"] else "fail"
    for task,r in rows.items():
        if not task.startswith("kinetix/"):
            continue
        m = r["long"]
        probe = r.get("probe")
        run = r.get("training", {})
        result = run.get("native")
        trained = " → ".join(str(result[k]["successes"]) for k in ("initial","trained")) if result else "—"
        native = "—"
        for session in r.get("native_pilots",{}).values():
            if session["trial"]["method"]=="nablapo" and session.get("original"):
                selection = session.get("fresh", session["original"])
                native = " → ".join(str(selection[k]["successes"]) for k in ("initial","trained"))
                native += f" / {selection['trained']['trials']}"
        link = f"[{probe['run']}](modal/{probe['run']}/receipt.json)" if probe else "—"
        lines.append(f"| {task[8:]} | {gate(r['smooth'])} | {gate(r['contact'])} | {m.get('original','—')} | "
                     f"{m.get('port','—')} | {m.get('shared_successes','—')} | {m.get('status','—')} | {link} | {trained} | {native} |")
    lines += ["", "| Player-1 game | Variant | Short traces passed | Short decisions | Matched episodes /100 | CPU forks |",
              "|---|---|---:|---:|---:|---:|"]
    for task,r in rows.items():
        if task.startswith("player1/"):
            lines.append(f"| {task[8:]} | {r['variant']} | {r['short_passed']}/{r['short_total']} | "
                         f"{r['decisions']} | {r['episodes'].get('matched_steps_and_rewards','—')} | {r['snapshots']} |")
    write(str(out)+".json",report)
    import os
    links = os.path.relpath(root/"modal", Path(out).parent)
    Path(str(out)+".md").write_text("\n".join(lines).replace("](modal/",f"]({links}/").replace("](refined/",f"]({os.path.relpath(root/'refined', Path(out).parent)}/").replace("](windows/",f"]({os.path.relpath(root/'windows', Path(out).parent)}/")+"\n")
    return report
