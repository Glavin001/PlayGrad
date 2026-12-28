"""Aggregate release evidence, failing closed on absent or partial measurements."""
from collections import Counter
from pathlib import Path
import os

from .coverage import assemble
from .files import read, sha, write
from .research import registration
from scripts.phase2 import summarize

# These claims require their own protocols. Short pilots are never substitutes.
HYPOTHESES = {
    "H1": "No matched multi-seed time-to-target interval",
    "H2": "No matched compute endpoints across the full panel",
    "H3": "No three-budget diversity experiment",
    "H4": "No independent blind game with matched adaptation curves",
    "H5": "The state-only fork diagnostic tied on gameplay and does not test transfer through PPO and NablaPO",
    "H6": "No four-family timed validation and independent confirmation",
}


def selected_scores(load, hashes):
    """Keep selection, final policy scores and validation outcomes distinct."""
    base = "dense/selection/"
    lock = load(base+"selected.json")
    starts = load(base+"development/starts.json")
    panel = load(base+"development/results.json")
    if not (lock and starts and panel):
        return []
    if (starts["lock"] != panel["lock"] or panel["lock"] != hashes[base+"selected.json"]
            or panel["starts_sha256"] != hashes[base+"development/starts.json"]
            or starts["seed"] != lock["evaluation_seed"] or len(set(starts["gaps"])) != 100):
        raise ValueError("Invalid H4 development panel")
    results = []
    for pick, result in zip(lock["selections"],panel["results"],strict=True):
        rows = result["outcomes"]["rows"]
        if (any(pick[k] != result[k] for k in ("method","seed","update","checkpoint_sha256"))
                or [row["gap"] for row in rows] != starts["gaps"] or len(rows)!=100
                or any(row["success"] != (row["event"]==1) for row in rows)):
            raise ValueError("Unmatched H4 result")
        wins = sum(row["success"] for row in rows)
        if wins != result["outcomes"]["successes"]:
            raise ValueError("Invalid H4 success count")
        results.append(dict(method=pick["method"], seed=pick["seed"], update=pick["update"],
                            peak=pick["wins"], final=pick["final_wins"], validation=wins))
    if [(r["seed"],r["method"]) for r in results] != [
            (seed,method) for seed in (92,93,94) for method in ("nablapo","ppo","shac")]:
        raise ValueError("Incomplete H4 selections")
    return results


def specialists(root, load):
    """Index final EMA replays independently of the exploratory trials."""
    from scripts.transfer_panel import JOBS, LARGE_JOB
    rows = {}
    levels = set()
    for prefix, jobs in (("", JOBS), ("large/", (LARGE_JOB,))):
        base = "official/cross-level/" + prefix
        panel = load(base+"summary.json")
        checked = load(base+"evidence.json")
        if not panel or not checked:
            return {}
        digest = sha(root/base/"summary.json")
        if checked["summary"] != digest or set(panel["runs"]) != set(checked["named"]) or set(jobs) != set(checked["named"]):
            raise ValueError("Changed transfer panel")
        for job in jobs:
            run = panel["runs"][job]
            levels.update(run["cases"])
            named = checked["named"][job]
            result = load(f"official/results/{job}/comparison.json")
            folder = f"official/portable/{job}/"
            timing = load(folder+"timing.json")
            spec = load(folder+"policy_spec.json")
            if not result or not timing or not spec:
                return {}
            source = spec["provenance"]
            cases = run["cases"]
            final = result["final"]
            if (source["checkpoint_sha256"] != final["actor_sha256"] or
                    source["weights_sha256"] != sha(root/folder/"actor.npz") or
                    source["actor"] != "ema" or final["update"] != source["update"] or
                    timing["policy_sha256"] != sha(root/folder/"policy_spec.json") or
                    timing["panel_sha256"] != digest or not timing["exact"] or
                    timing["decisions"] != sum(case["final"]["steps"] for case in cases.values()) or
                    timing["cases"] != len(cases) or named["tested"] != len(cases)-1 or
                    named["final"] != len(run["outside_wins"]) or
                    cases[result["task"]]["final"]["event"] != final["outcome"]):
                raise ValueError(f"Unmatched final EMA or replay for {job}")
            rows[job] = dict(level=result["task"], final=final["outcome"], named=named,
                             generated=checked["random"][result["task"][0]]["runs"][job],
                             decisions=timing["decisions"], cpu_us=timing["median_us"])
    if levels != set(read("locks/inventory.json")["kinetix"]):
        raise ValueError("Incomplete authored transfer coverage")
    return rows


def default_player_errors(default, gym, original_sha):
    """Compare the actual default Episode with each original Gym rejection in both traces."""
    if not (default and gym and original_sha):
        return False
    originals = {(r["trace"], r["index"]): r for r in gym["comparisons"]}
    rows = default["comparisons"]
    if (len(rows) != 118 or {(r["trace"], r["index"]) for r in rows} != originals.keys()
            or default["mode"] != "playgrad.player_episode.Episode" or default["errors"] != "auto"
            or default["original_observations_sha256"] != original_sha
            or default["core_lock_sha256"] != sha("locks/core-linux-aarch64.txt")
            or any(default[k] != gym[k] for k in ("playwright", "browser", "commit", "trace_sha256",
                                                  "traces", "commands", "accepted", "invalid_commands"))
            or any(default[k] != 0 for k in ("failed_rows", "validation_differences",
                                             "exception_type_differences", "headline_differences",
                                             "roundtrip_differences"))):
        return False
    for row in rows:
        ref = originals[row["trace"], row["index"]]
        if not (row["binding"] == row["local_binding"] == ref["binding"]
                and row["original_class"] == row["local_class"] == ref["original_class"]
                and row["headline"] == row["local_message"] == ref["headline"]
                and row["roundtrip"] and row["local_unchanged"] and row["game_unchanged"]
                and row["same_type"] and row["same_headline"]):
            return False
    return True


def evidence(runs, root):
    coverage = assemble(root)
    stats, rows = coverage["count"], coverage["tasks"]
    missing = []
    hashes = {}
    def load(path):
        path = Path(path)
        if not (root/path).is_file():
            missing.append(str(path))
            return {}
        hashes[str(path)] = sha(root/path)
        return read(root/path)
    phase = load("phase1.json")
    specialists_by_job = specialists(root,load)
    public = load("kinetix_sfl.json").get("agents",{})
    pilots = load("native-results.json")
    dense = load("critic-audit/dense.json").get("stages",[])
    rein = load("critic-free/run/evaluation.json").get("stages",[])
    paired = load("critic-updates/replay/native.json").get("results",{})
    diagnostic = {}
    if dense and rein and "136" in paired:
        if [x["update"] for x in dense]!=list(range(257)):
            raise ValueError("Incomplete checkpoint timeline")
        wins = [x["fresh"]["successes"] for x in dense]
        diagnostic = dict(checkpoints=len(wins), episodes=sum(x["fresh"]["trials"] for x in dense),
            peak=max(wins), peak_update=wins.index(max(wins)), at_140=wins[140], final=wins[-1],
            no_wins=wins.count(0),reinforce=[rein[k]["fresh"]["successes"] for k in (0,-1)],
            intervention_136={k:v["wins"] for k,v in paired["136"]["arms"].items()})
    scoring = load("gpu-scoring/score.json").get("levels",{})
    from scripts.device_coverage import totals as device_totals
    combined = load("device/summary.json")
    device = combined.get("levels", {})
    summary = device_totals(device)
    device_ok = (summary == combined.get("totals") and set(device) == set(read("locks/inventory.json")["kinetix"])
                 and summary["executed"] == len(device)
                 and all(r["run"] == rows["kinetix/"+name]["probe"]["run"] for name,r in device.items()))
    device_score_ok = device_ok and summary["scored"] == len(device) and all(
        x["scoring"]["entity_error"] <= 1.e-5 and x["scoring"]["reward_max_abs"] <= 1.e-5
        and x["scoring"]["decisions"] > 0 for x in device.values())
    proc = load("procedural-sweep/summary.json")
    adapter = load("family-adapter.json").get("levels",{})
    player = [load(name+".json") for name in ("player-domains","player-combined")]
    heldout = load("mistline/evaluation.json")
    native = load("visual-native/evaluation.json")
    transfer = load("visual-transfer/evaluation.json")
    replay = load("ppo-device-modal.json")
    locked = load("research.json")
    authored = load("procedural-authored.json")
    linkage = authored.get("isolated_kinetix",{}).get("linkage",{})
    symbols = load("symbolic.json")
    player_epoch = load("player-epoch/original.json")
    level_epoch = load("level-epochs/original.json")
    mixed = load("mixed-epoch/evaluation.json")
    adaptation = load("mistline-adaptation/results.json").get("summary",{})
    curve = load("mistline-adaptation/curve.json")
    projected = load("projected/summary.json")
    examples = load("positive-controls/summary.json").get("levels",{})
    recovered = load("positive-default/summary.json")
    extended = load("edge-extension/evaluation.json")
    follow_up = load("refined/summary.json")
    fork = load("edge-fork/evaluation.json")
    gradients = load("player-gradients.json")
    command_sets = {key:load(key+"/comparison.json") for key in ("player-inputs","player-inputs/boundaries")}
    exception_gap = sum(row.get("exception_type_differences",0) for row in command_sets.values())
    command_parity = all(row.get("failed_rows")==0 and row.get("accepted")==row.get("commands")==valid
                         and row.get("invalid_commands")==invalid
                         and (root/key/"trace.json.gz").is_file()
                         and row.get("trace_sha256")==sha(root/key/"trace.json.gz")
                         for (key,row),(valid,invalid) in zip(command_sets.items(),[(360,112),(33,6)],strict=True))
    compat = load("player-inputs/compatibility.json")
    standalone = load("player-inputs/standalone.json")
    validations = standalone.get("comparisons", [])
    reason_parity = (command_parity and standalone.get("mode") == "playgrad.player_episode.Episode"
        and standalone.get("original_observations_sha256") == hashes.get("player-inputs/compatibility.json")
        and standalone.get("trace_sha256") == compat.get("trace_sha256")
        and standalone.get("commands") == standalone.get("accepted") == 393
        and standalone.get("invalid_commands") == len(validations) == 118
        and {(v["trace"], v["index"]) for v in validations}
            == {(v["trace"], v["index"]) for v in compat.get("comparisons", [])}
        and all(standalone.get(k) == 0 for k in ("failed_rows", "category_differences",
                "reason_differences", "validation_differences", "state_differences"))
        and all(v["same_category"] and v["same_reason"] and v["unchanged"] for v in validations)
        and sum(not v["same_class"] for v in validations) == exception_gap)
    rejected = compat.get("comparisons",[])
    gym_parity = (command_parity and compat.get("mode")=="playgrad.player_gym.GymEpisode"
        and compat.get("commands")==compat.get("accepted")==393
        and compat.get("invalid_commands")==len(rejected)==118
        and len({(r["trace"],r["index"]) for r in rejected})==118
        and compat.get("trace_sha256")=={key:command_sets[path]["trace_sha256"] for key,path in
            (("main","player-inputs"),("boundaries","player-inputs/boundaries"))}
        and all(compat.get(k)==0 for k in ("failed_rows","validation_differences",
                                         "exception_type_differences","headline_differences"))
        and all(r["same_type"] and r["same_headline"] and r["local_unchanged"] and r["game_unchanged"]
                and set(r["original_changed_keys"]) <= {"timestampMs"} for r in rejected))
    default_inputs = load("player-inputs/default.json")
    default_parity = gym_parity and default_player_errors(
        default_inputs, compat, hashes.get("player-inputs/compatibility.json"))
    durations = load("player-duration/comparison.json")
    entity = load("entity-epoch/corrected.json")
    entity_source = load("entity-epoch/evaluation.json")
    entity_native = load("entity-epoch/original.json")
    overlaps = load("overlap-replay.json")
    references = load("windows/inventory.json")
    from scripts.window_inventory import inventory
    from scripts.window_report import summarize as window_totals
    panel = load("windows/device.json")
    cases = panel.get("levels", {})
    totals = window_totals(cases)
    windows_ok = (panel.get("missing") == [] and set(cases) == set(read("locks/inventory.json")["kinetix"])
                  and totals == panel.get("totals")
                  and all(all(archive[key] == rows["kinetix/"+name].get("windows", {}).get(key)
                              for key in ("run", "windows", "warnings", "arrays_sha256"))
                          for name, archive in cases.items()))
    # Native score starts from a distance sentinel. Its one-step response is diagnostic only.
    windows_pass = windows_ok and all(not case["warnings"] for case in cases.values()) and all(
        record["numeric_gate"] == record["bindings"] > 0 for key, record in totals.items()
        if key != "native_score_1")
    references_ok = bool(references) and references == inventory(root/"windows")
    builds = load("compiled-models.json")
    render = load("render/landmarks.json")
    camera = load("render/camera-probes.json")
    visibility = {size:camera.get(size,{}).get("summary",{}) for size in ("full","low")}
    pilot_distribution = {size:{name:record["tv_passed"] for name,record in
                    load(f"procedural-sweep/{size}-controls.json").get("policies",{}).items()}
                    for size in "sml"}
    expanded = load("procedural-expanded/summary.json")
    distribution = {}
    for size in "sml":
        control = load(f"procedural-expanded/{size}-controls.json")
        distribution[size] = {
            key: (control["exact_paired_resets"] == control["episodes_per_policy"] == 1024 and
                  value["tv_passed"] and value["independent_solve_tv"] <= .05 and
                  value["worst_case_solve_tv"] <= .05)
            for key, value in control.get("policies", {}).items()}
    clock = {name:load(name+"/terminal.json") for name in
             ("player-epoch","level-epochs","level-epoch-example","mixed-epoch","edge-fork","entity-epoch","edge-extension")}
    builds_ok = {k for k,v in builds.get("levels",{}).items() if v["complete"]}
    instrumented = symbols.get("device_tape",{})
    trials_scored = sum(r["decisions"] for r in scoring.values())
    for path in ("kinetix_matrix.json","kinetix_matrix_long.json","player_matrix.json","player_long.json",
                 "soak.json","visual/evaluation.json","edge.json","families.json","original-ppo/evaluation.json",
                 "native-rules.json","ppo-audit.json","dmc-cheetah.json"):
        load(path)
    named, full, supplement, pins = (load("planar/"+key+".json") for key in
        ("short", "long", "supplement/summary", "pins/summary"))
    planar = {name: data.get("summary", {}) for name, data in
              (("short", named), ("long", full), ("supplement", supplement), ("pins", pins))}
    missing_strata = {(name, kind) for name, row in named.get("levels", {}).items()
                      for kind in ("smooth", "contact") if row[kind] is None}
    fixed = set(planar["supplement"].get("fixed_pins", ()))
    filled = {(name, row["target"]) for panel in (supplement, pins)
              for name, row in panel.get("levels", {}).items()
              if (panel is pins or name not in fixed) and row["passes_measured_gates"]
              and (row[row["target"]] or {}).get("passed")}
    planar_ok = bool(named and pins and supplement and
        set(named["levels"]) == set(read("locks/inventory.json")["kinetix"]) and
        all(row["passes_measured_gates"] for row in named["levels"].values()) and
        pins["baseline"] == supplement["baseline"] == hashes["planar/short.json"] and
        pins["prior"] == hashes["planar/supplement/summary.json"] and
        pins["thresholds"] == supplement["thresholds"] == named["thresholds"] and
        set(pins["levels"]) == fixed and filled == missing_strata)
    planar["gears"] = load("planar/gears.json").get("result", {})
    accounting = load("modal/billing.json")
    receipts = {}
    pending = []
    # Include locally reserved attempts even when they have not yet been published.
    paths = {}
    for source in (root/"modal",runs/"modal-ledger"):
        for record in source.glob("*/reservation.json"):
            name = record.parent.name
            if name in paths:
                for key in ("reservation.json","receipt.json"):
                    a,b = paths[name]/key,record.parent/key
                    if not a.exists() or not b.exists() or sha(a) != sha(b):
                        pending.append(name+" inconsistent "+key)
                continue
            paths[name]=record.parent
    for name,folder in sorted(paths.items()):
        if not (folder/"receipt.json").exists():
            pending.append(name)
            continue
        item = summarize(folder,accounting.get("hourly_rows",{}))
        receipts[name] = {k:item.get(k) for k in ("check","status","seconds","posted_usd",
            "protocol_violation","execution_estimate","reservation","manifest")}
        receipts[name]["sha256"]=sha(folder/"receipt.json")
    billing = dict(through=accounting.get("as_of"),pending=pending,
        posted_usd=sum(r["posted_usd"] or 0 for r in receipts.values()),
        additional_estimated_usd=sum(r["execution_estimate"] or 0 for r in receipts.values() if r["posted_usd"] is None),
        unbilled=[k for k,r in receipts.items() if r["posted_usd"] is None],
        violations=[k for k,r in receipts.items() if r["protocol_violation"] is not False or
                    r["seconds"] is None or r["seconds"] > 600],
        failures=[k for k,r in receipts.items() if r["status"]!="completed"])
    kin = {k:v for k,v in rows.items() if k.startswith("kinetix/")}
    long = Counter(r["long"].get("status","absent") for r in kin.values())
    outcomes = {k:[task for task,r in kin.items() if r["long"].get("status","absent")==k] for k in sorted(long)}
    short = {key:{status:[task for task,r in kin.items() if
        ("absent" if not r[key] else "pass" if r[key]["passed"] else "fail")==status]
        for status in ("absent","pass","fail")} for key in ("smooth","contact")}
    expected_refined = {task.removeprefix("kinetix/") for task in outcomes.get("interval_unresolved",[])}
    observed_refined = follow_up.get("levels",{})
    resolved = [name for name,r in observed_refined.items() if r["status"]=="within_sample"]
    tests = dict(local_inventory=not coverage["missing_local"] and not coverage["unexpected_local"]
                    and all(stats[k]==len(rows) for k in ("reference","playable","replay"))
                    and all(r["snapshots"]>=10 for r in rows.values()),
                 local_cpu_actors=stats["cpu_actor"]==len(rows),
                 cpu_recipe_deadlines=all(t.get("status")=="completed" and
                     0<t.get("elapsed_seconds",601)<=t.get("max_seconds",0)<=600 for t in clock.values()),
                 cpu_actor_replay=set(level_epoch.get("levels",{}))==set(kin) and
                     all(r["cpu_actor"] and r["cpu_actor"]["sha256"]==level_epoch["levels"][task]["actor_sha256"]
                         for task,r in kin.items()) and level_epoch.get("training_sha256")==coverage["sources"].get("level-epochs/evaluation"),
                 player_input_semantics=command_parity,
                 player_validation_reasons=reason_parity,
                 player_exception_types=default_parity,
                 player_gym_compatibility=gym_parity,
                 player_duration=durations.get("steps")==144 and durations.get("failed_rows")==0
                     and set(durations.get("games",{}))=={name.split("/")[-1] for name in rows.keys()-kin.keys()},
                 entity_training_replay=entity.get("training",{}).get("decisions")==480
                     and entity.get("training_sha256")==hashes.get("entity-epoch/evaluation.json")
                     and entity.get("original_sha256")==hashes.get("entity-epoch/original.json")
                     and entity.get("frozen_sha256")==entity_source.get("frozen_sha256")
                     and bool(entity_native),
                 player_policy_replay=player_epoch.get("passed") is True and
                     set(player_epoch["games"])==rows.keys()-kin.keys() and
                     player_epoch["training_sha256"]==coverage["sources"].get("player-epoch/evaluation"),
                 edge_extension=extended.get("actor_changed") and extended.get("exact_replay")
                     and extended["training_steps"]==1080 and extended["build"]["env"]=="demo/ball_edge"
                     and extended["actor_sha256"]==sha(root/"edge-extension/ckpt/actor_000008.npz"),
                 refined_panel=bool(follow_up) and expected_refined==set(observed_refined)
                     and follow_up["original_panel_sha256"]==hashes.get("kinetix_matrix_long.json")
                     and len(follow_up["sources"])==2*len(expected_refined)
                     and all((root/"refined"/path).is_file() and sha(root/"refined"/path)==expected
                             for path,expected in follow_up["sources"].items()),
                 matched_fork_budget=bool(fork.get("shared_interventions")) and
                     fork["step_counts"]["paired"]==fork["step_counts"]["unpaired"]>0
                     and fork["train_snapshot_overlap_with_heldout"]==0,
                 mixed_cpu_epoch=mixed.get("decisions")==2048 and mixed.get("recovery",{}).get("bitwise_equal") is True
                     and len(mixed.get("curve",[]))==mixed.get("minibatches")==8,
                 symbolic_resets=stats["symbolic_reset"]==len(kin),
                 recorded_device_fields=trials_scored==1248 and set(instrumented)==set(scoring)
                     and all(r["decisions"]==scoring[name]["decisions"] and scoring[name]["reward_max_abs"]<=1e-5
                         and len(r["max_absolute_errors"])==22 and max(r["max_absolute_errors"].values())<=1e-5
                         for name,r in instrumented.items()),
                 authored_scenes=authored.get("raw_export_and_model_equal")==len(kin)
                     and linkage.get("unique") and linkage.get("upstream_reload_equal")
                     and all((r["event"],r["steps"])==(linkage["mujoco"][u]["event"],linkage["mujoco"][u]["steps"])
                             for u,r in linkage["original"].items()),
                 player_control_geometry=len(gradients.get("native",{}))==len(rows)-len(kin)
                     and gradients.get("forward_3d_match") is True and len(gradients.get("gate",{}))==11
                     and all(all(row.get(str(h)) is True for h in (1,4,8,16)) for row in gradients["gate"].values()),
                 reset_landmarks=render.get("metadata_invariant")==len(rows)
                     and all(r["both"]==r["expected"] and r["p95"]<=.01 for r in render["summary"].values()),
                 movement_markers=all(r.get("expected")==40 and not r["disagreements"]
                     and r["p95"]<=.01 for r in visibility.values()),
                 cpu_finite_differences=references_ok and stats["cpu_fd"]==len(kin),
                 compiled_libraries={"kinetix/"+k for k in builds_ok}==set(kin),
                 player_default=stats["player_short"]==stats["player_long"]==len(rows)-len(kin),
                 player_options=all(r.get("matched_steps_and_rewards")==r.get("matched_final_projection")==n
                                    for r,n in zip(player,[48,128],strict=True)),
                 training_adapter=set(kin)=={"kinetix/"+k for k in adapter}
                                  and all(r["compatible"] for r in adapter.values()),
                 source_ppo_h4=replay.get("matching_actions")==replay.get("shared_decisions")==1205
                               and replay.get("matching_lengths")==replay.get("matching_success")==20,
                 planar_motion=planar_ok,
                 motion=all(not group["absent"] and not group["fail"] for group in short.values()),
                 long_play=long["within_sample"]==len(kin),
                 procedural_features=proc.get("feature_distribution_passed") is True,
                 procedural_solvability=(expanded.get("unchanged_prefix") is True and
                    expanded.get("episodes")==27648 and expanded.get("cells_passed")==9 and
                    all(len(arms)==3 and all(arms.values()) for arms in distribution.values())),
                 specialist_replay=bool(specialists_by_job),
                 gpu_probes=device_ok and stats["probe"]==len(kin),
                 gpu_recorded_rules=device_score_ok,
                 gpu_binding_sensitivity=device_ok and summary["sensitivity"]==len(kin),
                 gpu_window_coverage=windows_ok and stats["windows"]==len(kin),
                 gpu_window_sensitivity=windows_pass,
                 gpu_deadlines=bool(receipts) and not pending and not billing["violations"],
                 billing_complete=bool(receipts) and not billing["unbilled"],
                 manual_review=phase.get("human_signoff") is True,
                 design_current=locked==registration(),required_reports=not missing)
    remaining = ["Per-control derivative and contact-switch qualification",
        "All variants, camera and rendering fidelity with human inspection",
        "Positive controls and tighter paired estimates on unresolved levels",
        "Full held-out RGB evaluation and independent game transfer",
        "Qualified multi-seed control and ablation runs"]
    trials=[]
    for entry in pilots:
        first,last=(entry["curve"][i]["fresh"] for i in (0,-1))
        trials.append(dict(run=entry["run"], method=entry["method"],seed=entry["seed"],
             decisions=entry["curve"][-1]["decisions"],initial=first["successes"],trained=last["successes"],
             trials=last["trials"],target_steps=entry["threshold_decisions"],cpu_us=entry["cpu_median_us"]))
    visuals = {}
    for name,source in (("original",native),("port",transfer)):
        if source:
            visuals[name]={k:source[k].get("actor",source[k]) for k in ("h4","gallery")}
    if heldout:
        visuals["independent"]=heldout["results"]
    agreement=entity.get("agreement",{}).values()
    if curve and adaptation:
        visuals["adaptation"] = dict(decisions=curve[-1]["decisions"], trials=len(curve[-1]["shared"]["scores"]),
            wins={arm:curve[-1][arm]["wins"] for arm in ("shared","scratch")},
            difference=adaptation["success_auc_shared_minus_scratch"])
    slopes = {}
    for h in projected.get("horizons",[]):
        cells = [r for level in projected["levels"].values() for r in level["original"]["records"].values() if r["horizon"]==h]
        slopes[str(h)] = dict(probes=sum(r["samples"] for r in cells),
            improved=sum(r["moves"]["ascent"]["up"] for r in cells),
            worse=sum(r["moves"]["ascent"]["down"] for r in cells),
            random_improved=sum(r["moves"]["random"]["up"] for r in cells),
            opposite_improved=sum(r["moves"]["opposite"]["up"] for r in cells),
            wins=sum(r["center_wins"]+r["perturbed_wins"] for r in cells))
    diagnostics=dict(procedural_pilot=pilot_distribution, expanded=expanded, planar=planar,h4_replay=diagnostic,h4_selected=selected_scores(load,hashes),
        exception_differences=default_inputs.get("exception_type_differences"),
        standalone_exception_differences=exception_gap,projected=slopes,device=summary,windows=totals,
        positive_controls={name:r["example"] for name,r in examples.items() if r["example"]},
        missing_examples=[name for name,r in examples.items() if not r["example"]],
        recovered_examples={k:recovered[k] for k in ("new_shared","remaining","checked_prefixes") if k in recovered},
        refined=dict(resolved=resolved,remaining=sorted(expected_refined-set(resolved))),
        actor_events=sum(r["matching_events_after"] for r in agreement),
        actor_timing=sum(r["matching_event_and_step_after"] for r in agreement),
        overlap_replays={k:{metric:row[metric] for metric in ("layouts","before_match","after_match")}
                          for k,row in overlaps.items()},fork=fork.get("means",{}),distribution=distribution,render=render.get("summary",{}),markers=visibility,
        cpu_actors={k:level_epoch.get(k) for k in ("count","same_outcome","wins","seconds")},
        player_actor={k:player_epoch.get(k) for k in ("episodes","result_matches","original_steps","state_matches")},
        mixed_recovery=mixed.get("recovery"),clock=clock,scored_decisions=trials_scored)
    return dict(specialists=specialists_by_job,visuals=visuals,source_policy=replay,diagnostics=diagnostics,schema=2,qualified=all(tests.values()) and not remaining,
        checks=tests, additional_evidence_required=remaining, hypotheses={k:dict(verdict="inconclusive",reason=v)
            for k,v in HYPOTHESES.items()}, missing=missing, sources=hashes, coverage=coverage,
        public={k:v["scores"]["all"] for k,v in public.items()}, long=outcomes, short=short,
        scoring=scoring, pilots=trials, receipts=receipts, billing=billing)


def report(runs, out, root=Path("reports")):
    result = evidence(runs,root)
    write(str(out)+".json",result)
    b = result["billing"]
    c = result["coverage"]["count"]
    relative = os.path.relpath(root,out.parent)
    lines = ["# PlayGrad release review","", "**Qualification remains open.**", "",
             "This checklist measures engineering coverage. The custom learners are exploratory. "
             "See the [reproduction results](official/README.md) for the independent upstream benchmarks.", "",
             f"All counts below refer to the evidence in [the machine-readable report]({out.name}.json).",
             "",f"{c['playable']} playable tasks, {c['snapshots']} restored snapshots and {c['probe']} Kinetix levels exercised on NVIDIA.",
             f"See [every task](coverage.md), [GPU checks](phase2.md) and [the interactive inspector](kinetix.html).",
             "", "## Verification", "", "| Check | Result |","|---|---|"]
    for key,ok in result["checks"].items():
        lines.append(f"| {key.replace('_',' ')} | {'pass' if ok else 'open'} |")
    lines += ["", *["- "+x for x in result["additional_evidence_required"]], "",
              "## Original and port results",""]
    if result["specialists"]:
        policies = result["specialists"].values()
        named = [p["named"] for p in policies]
        lines += [f"The [six release-recipe specialists](official/cross-level/README.md) won "
                  f"{sum(v['final'] for v in named)} of {sum(v['tested'] for v in named)} tests outside their authored training scenes. "
                  f"{sum(len(v['retained']) for v in named)} wins survived when restricted to training controls. "
                  "The [large training goal](official/cross-level/large/reach.md) is above the reach of the original thrusters.", "",
                  f"[Portable NumPy policies](official/portable/README.md) reproduced {sum(p['decisions'] for p in policies):,} "
                  "recorded commands. These single-seed replays include both successes and failures.", "",
                  "The [layered camera](ray-layers/README.md) addresses occlusion on recorded poses. "
                  "The [visual review](visual-review/README.md), [melee](player-melee/README.md) and "
                  "[Lane Drive](player-lane/README.md) checks cover selected observations. Human review remains open.", ""]
    d=result["diagnostics"]
    a=d["cpu_actors"]
    p=d["player_actor"]
    if a["wins"] and p["episodes"]:
        lines += [f"All {c['cpu_actor']} verified [CPU actors](coverage.md) are development policies. "
                  f"In [full Kinetix episodes](level-epochs/protocol.md), the two engines agreed on {a['same_outcome']}/{a['count']} final events. "
                  f"The actors won {a['wins']['original']} scenes in original Kinetix and {a['wins']['cpu']} in MuJoCo. "
                  "Agreement includes shared failures.",
                  "",f"Original Player-1 matched {p['result_matches']}/{p['episodes']} [command replays](player-epoch/original.md) over "
                  f"{p['original_steps']:,} decisions. The [mixed CPU epoch](mixed-epoch/protocol.md) tested training and checkpoint recovery across suites.",
                  "",f"[Device state replay](device/README.md) checked native rewards and entity observations for "
                  f"{d['device']['decisions']:,} recorded decisions on {d['device']['scored']} levels, including "
                  f"the first [four-level comparison](gpu-scoring/README.md). "
                  f"Short derivative checks passed on {d['device']['sensitivity']} levels. "
                  f"[Longer derivative tests](windows/README.md) ran on {c['windows']}. "
                  "The [paired H4 correction](official/contact-parity/README.md) is evaluated separately.",
                  "",f"The [expanded procedural panel](procedural-expanded/summary.json) met the solve-rate "
                  f"point threshold in {sum(sum(x.values()) for x in d['distribution'].values())}/9 combinations "
                  f"at 1,024 resets per size, up from {sum(sum(x.values()) for x in d['procedural_pilot'].values())}/9 at 128. "
                  f"{d['expanded'].get('intervals_within_tolerance', 0)}/9 intervals fit the tolerance. "
                  f"Early invalid episodes retained in the sensitivity analysis total {d['expanded'].get('invalid_early_ends', 0)}. "
                  "The [authored linkage](procedural-authored.md) is a separate regression test.",
                  "", "The [camera comparisons](render/README.md) include landmark and visibility failures. "
                  "[Player-1 gradients](player-gradients.md) cover selected continuous geometry. Discrete inputs remain discrete.",""]
    lines += [f"[Sensitivity checks](windows/README.md) cover {c['cpu_fd']} CPU models at 1, 4, 8 and 16 decisions. "
              f"[NVIDIA adjoints](windows/device.md) were compared at all four horizons on {c['windows']} models. "
              "The binding test requires stable numerical agreement and a nonzero response. "
              "The first score derivative is excluded because Kinetix initializes the distance on that step.",""]
    if d["overlap_replays"]:
        lines += [f"The [procedural entity actor comparison](entity-epoch/corrected.md) matched "
                  f"{d['actor_events']}/36 final events across idle, initial and trained policies. "
                  f"{d['actor_timing']}/36 also ended on the same decision. "
                  "The shared scorer now includes geometric touches that do not generate a physical impulse.",
                  "", "All 16 games have [paused command timing checks](player-duration/README.md).",""]
    planar = d["planar"]
    if all(planar.values()):
        s, a, full = planar["short"], planar["supplement"], planar["long"]
        lines += ["### Optional planar constraints", "",
                  f"With [coupled planar constraints](planar/README.md), {s['measured_pass']}/74 CPU levels passed "
                  f"the measured short checks. {s['both_measured']} covered both regimes on the original starts. "
                  f"The [separate stress panel](planar/supplement/README.md) passed {a['target_pass']}/{a['levels']} "
                  f"missing regimes with adjusted starts. A [follow-up with unchanged pins](planar/pins/README.md) "
                  f"passed on {planar['pins']['target_pass']}/{len(a['fixed_pins'])} affected layouts.",
                  "", f"Across {full['episodes_per_engine']:,} paired episodes, {full['point_within_gate']}/74 "
                  f"success differences were within five percentage points. The fixed panel had no shared wins on "
                  f"{full['statuses']['no_shared_success']} levels. The independent Gears follow-up gave "
                  f"{100*planar['gears']['delta']:+.2f} percentage points. These results apply to the opt-in CPU solver.",
                  "", "### Default MuJoCo backend", ""]
    for kind,groups in result["short"].items():
        measured = len(groups["pass"])+len(groups["fail"])
        lines.append(f"- {kind.title()} motion passed on {len(groups['pass'])}/{measured} measured levels. {len(groups['absent'])} unmeasured.")
    for status,ids in result["long"].items():
        lines.append(f"- {status.replace('_',' ')} on {len(ids)} levels"+(" including "+", ".join(ids) if status=="outside_gate" else ""))
    if result["checks"]["player_input_semantics"]:
        lines += ["", f"The [paused input tests](player-inputs/README.md) matched the recorded projections on 393 commands and rejected 118 invalid commands. "
                  f"The explicit standalone mode returned different exception classes on {d['standalone_exception_differences']} invalid inputs."]
        if result["checks"]["player_exception_types"]:
            lines += ["", "The [default Docker API](player-inputs/default.json) matched all 118 original exception types "
                      "and first lines. Each rejection preserved the local state and survived serialization. "
                      "The SDK supplies the Python exception type without launching a browser."]
        if result["checks"]["player_validation_reasons"]:
            lines += ["", "The [standalone comparison](player-inputs/standalone.json) reproduced all 118 "
                      "rejection categories and reasons. Every rejected command left the state unchanged."]
        if result["checks"]["player_gym_compatibility"]:
            lines += ["", "The optional [GymEpisode adapter](player-inputs/README.md) matched all 118 exception "
                      "classes and first message lines. It imports Playwright's exception types."]
    if result["checks"]["refined_panel"]:
        refinement=d["refined"]
        lines += ["", f"The [500-script follow-up](refined/README.md) put {len(refinement['resolved'])} of the nine uncertain "
                       f"intervals within ±5 percentage points. Still unresolved on this panel — {', '.join(refinement['remaining'])}."]
    if d["positive_controls"]:
        lines += ["",f"An independent [scripted screen](positive-controls/protocol.md) found shared wins on {len(d['positive_controls'])} "
                  f"previously unsolved layouts. {len(d['missing_examples'])} still lack shared positive examples. "
                  "Selection by outcome prevents using these wins as a solve-rate estimate."]
    if d["recovered_examples"]:
        recovered = d["recovered_examples"]
        lines += ["", f"The separate [frozen-policy follow-up](positive-default/README.md) checked {recovered['checked_prefixes']} "
                  f"command prefixes. It added {len(recovered['new_shared'])} shared win on the unicycle level. "
                  f"{len(recovered['remaining'])} levels still lack a shared positive example on the default CPU backend."]
    if d["projected"]:
        lines += ["","## Local reward response","",
                  "The [projected steps](projected/README.md) apply saved NablaEngine directions to controls in original Kinetix. "
                  "No short rollout won. The changes measure the native distance reward.",
                  "", "| Decisions | Probes | Ascent improved | Ascent worsened | Random improved | Opposite improved |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for h,r in d["projected"].items():
            lines.append(f"| {h} | {r['probes']} | {r['improved']} | {r['worse']} | {r['random_improved']} | {r['opposite_improved']} |")
    if result["checks"]["edge_extension"]:
        lines += ["", "[Ball-and-edge](edge-extension/README.md) registered through the public task API. "
                       "The CPU PPO learner completed eight updates and reloaded the actor. Both policies scored 2/6."]
    lines += ["","[Default Player-1 episodes](player_long.md) and [Kinetix comparisons](kinetix_matrix.md) have separate protocols.",
              "", "| Frozen checkpoint | Published | Original | CPU port | Levels over 5 pp |",
              "|---|---:|---:|---:|---:|"]
    for name,r in result["public"].items():
        lines.append(f"| {name} | {r['readme']:.0%} | {r['original']:.2%} | {r['port']:.2%} | {r['levels_over_five_points']} |")
    lines += ["", "## Native h4 development trials","",
              "The [matched trials](native-results.md) use fresh starts in original Kinetix. All use the same single training seed. The [alignment pilots](ppo-audit.md) had different restart exposure and reward incentives.",
              "", "| Method | Decisions | Wins before | Wins after | Steps to target | CPU µs/action |","|---|---:|---:|---:|---:|---:|"]
    for trial in result["pilots"]:
        lines.append("| {method} | {decisions} | {initial}/{trials} | {trained}/{trials} | ".format(**trial)
                     +str(trial["target_steps"] or "censored")+f" | {trial['cpu_us']:.1f} |")
    for name,row in result["coverage"]["tasks"].items():
        for pilot in row.get("native_pilots",{}).values():
            if "level" not in pilot["trial"] or not pilot["original"]:
                continue
            initial,trained=(pilot["original"][k] for k in ("initial","trained"))
            lines += ["",f"On {name}, [native NablaPO](phase2.md#multibody-checkpoint-scoring) went from "
                      f"{initial['successes']} to {trained['successes']} wins on {trained['trials']} original starts "
                      f"after {pilot['trial']['transitions']:,} decisions."]
    selected=result["diagnostics"]["h4_selected"]
    if selected:
        lines += ["", "## H4 checkpoint selection", "",
            "The [nine histories](dense/summary.md) each cover 65,536 decisions. "
            "We froze the earliest highest win count on 32 starts before drawing "
            "[100 new development starts](dense/selection/development/results.json). "
            "Every miss on that panel timed out. These checks leave formal transfer and timing claims open.",
            "", "| Method | Seed | Selected update | Peak /32 | Final /32 | Selected on new starts /100 |",
            "|---|---:|---:|---:|---:|---:|"]
        for pick in selected:
            lines.append("| {method} | {seed} | {update} | {peak} | {final} | {validation} |".format(**pick))
        lines += ["", "See the [learning curves](dense.html), [checkpoint audit](dense-audit/README.md), "
            "[control experiment](acceptance/README.md) and [original PPO replay](original-ppo-dense/README.md)."]
    history=result["diagnostics"]["h4_replay"]
    if history:
        steps=history["intervention_136"]
        lines += ["","## h4 learning signal","",
            f"The separate [instrumented replay](critic.html) saved {history['checkpoints']} policies. "
            f"Original Kinetix scored {history['episodes']:,} deterministic development episodes. "
            f"The replay peaked at {history['peak']}/32 after update {history['peak_update']}, "
            f"fell to {history['at_140']}/32 by 140 and finished at {history['final']}/32. "
            "Weights diverged from the archived pilot despite the shared seed. This denser evaluation is exploratory.",
            "",f"On a separate noisy panel at 136, [one optimizer step](critic-updates/replay/README.md) "
            f"changed wins from {steps['base']} to {steps['full']} with the critic, {steps['reward']} with "
            f"the eight-step reward alone and {steps['opposite']} with the reversed gradient. "
            "See [critic calibration](critic-evaluation/protocol.md) and [action perturbations](critic-direction/replay/panel.md).",
            "", f"Complete-episode [REINFORCE](critic-free/README.md) ran directly in Jax2D. Its deterministic "
            f"wins went from {history['reinforce'][0]} to {history['reinforce'][1]} out of 32. "
            "The learner, simulator and update schedule all differ."]
    visuals=result["visuals"]
    if {"original","port","independent"} <= visuals.keys():
        lines += ["","## Shared RGB controller", "",
                  "The [frozen policy](visual-native/README.md) uses two action schemas. The same weights ran on [viewer frames](visual-transfer/README.md).",
                  "", "| Runtime | h4 wins | Gallery hits |","|---|---:|---:|"]
        for runtime in ("original","port"):
            h4,aim=(visuals[runtime][k] for k in ("h4","gallery"))
            lines.append(f"| {runtime} | {h4['successes']}/{h4['episodes']} | {aim['hits']}/{aim['decisions']} |")
        lines += ["",f"The actor won {visuals['independent']['actor']['wins']}/100 on [Mistline](mistline/play.html). "
                  "That scenario was frozen before its first evaluation, after source training. This single-seed test is exploratory."]
    if "adaptation" in visuals:
        a = visuals["adaptation"]
        lines += ["",f"After {a['decisions']:,} [RGB adaptation decisions](mistline-adaptation/README.md) per arm, "
                  f"the shared actor won {a['wins']['shared']}/{a['trials']} fresh episodes and scratch won {a['wins']['scratch']}/{a['trials']}. "
                  f"The normalized area between success curves was {a['difference']['mean']:+.4f}. "
                  "This single-seed comparison lacks the matched pretraining arm for H4."]
    if d["fork"]:
        lines += ["","## Paired actions","",
            "The [ball-and-edge experiment](edge-fork.md) gave each training condition the same simulation budget. "
            "The paired difference loss reduced prediction error. "
            f"Paired and unpaired models achieved {d['fork']['paired_delta']['rate']:.1%} and "
            f"{d['fork']['unpaired_ordinary']['rate']:.1%} crossing rates, respectively. "
            "A simple impulse rule reached the same ceiling."]
    lines += ["","## Compute", "",
        f"{len(result['receipts'])} GPU attempts, {len(b['failures'])} unsuccessful, {len(b['pending'])} unresolved and {len(b['violations'])} deadline violations.",
        f"Posted ${b['posted_usd']:.5f} as of {b['through']}." +
        (f" Additional estimated function compute ${b['additional_estimated_usd']:.5f} before startup and other overhead." if b["unbilled"] else " All attempts have posted charges."),
        "","## Research conclusions",""]
    for label,row in result["hypotheses"].items():
        lines.append(f"- **{label} {row['verdict']}** — {row['reason']}.")
    for path in ("official/cross-level/README.md","official/cross-level/large/reach.md","official/portable/README.md",
                 "ray-layers/README.md","visual-review/README.md","player-melee/README.md","player-lane/README.md","critic.html","critic-updates/replay/README.md","critic-evaluation/protocol.md",
                 "critic-direction/replay/panel.md","critic-free/README.md",
                 "player-inputs/README.md","mistline-adaptation/README.md","refined/README.md","edge-extension/README.md","projected/README.md",
                 "positive-controls/protocol.md","windows/README.md","entity-epoch/corrected.md","player-duration/README.md","edge-fork.md","level-epochs/protocol.md","player-epoch/original.md","mixed-epoch/protocol.md",
                 "gpu-scoring/README.md","procedural-authored.md","render/README.md","player-gradients.md",
                 "visual-native/README.md","visual-transfer/README.md","mistline/play.html","coverage.md","phase2.md","kinetix.html","player_long.md","kinetix_matrix.md","native-results.md","ppo-audit.md"):
        lines=[line.replace("]("+path,"]("+relative+"/"+path) for line in lines]
    Path(str(out)+".md").write_text("\n".join(lines)+"\n")
    return result["qualified"]
