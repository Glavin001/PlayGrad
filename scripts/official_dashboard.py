"""Build a self-contained results explorer from public score fields only."""

import argparse
import base64
import io
import json
import math
import re
from hashlib import sha256
from pathlib import Path

from PIL import Image

from playgrad.files import sha
from scripts.official_playback import playback

TASKS = {
    "cartpole-swingup": ("Cartpole · dense", 881.5),
    "cartpole-swingup_sparse": ("Cartpole · sparse", None),
    "cheetah-run": ("Cheetah · run", 928.7),
}
# Converted preview policies in upstream/NablaPO/docs/results/bench/README.md.
# Separate from scores of these newly trained generic release policies.
LOCOMOTION = {
    "brax-halfcheetah": ("Brax · HalfCheetah", 17939.85),
    "brax-hopper": ("Brax · Hopper", 3276.25),
    "brax-walker2d": ("Brax · Walker2D", 6978.41),
    "hopper-hop": ("Hopper · hop", 470.68),
    "hopper-stand": ("Hopper · stand", 950.28),
    "walker-walk": ("Walker · walk", 982.16),
    "walker-run": ("Walker · run", 934.94),
    "walker-stand": ("Walker · stand", None),
}
TEMPLATE = Path(__file__).with_suffix(".html")


def optional(path):
    try:
        value = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def curve(path):
    raw = optional(path).get("results") or {}
    rows = []
    if not isinstance(raw, dict):
        return rows
    for key, row in raw.items():
        if (
            not isinstance(row, dict)
            or not key.isdigit()
            or row.get("update") != int(key)
        ):
            continue
        if (
            not number(row.get("return"))
            or row.get("actor") != "ema"
            or type(row.get("episodes")) != int
        ):
            continue
        rows.append({"u": int(key), "v": row["return"], "n": row.get("episodes")})
    return sorted(rows, key=lambda r: r["u"])


def bench(directory, verified, nominal):
    task = verified.get("task")
    if (
        not isinstance(task, str)
        or (task not in TASKS and task not in LOCOMOTION)
        or not number(verified.get("updates"))
    ):
        return None
    if task in LOCOMOTION:
        name = LOCOMOTION[task][0]
        target = 982.8 if task == "walker-walk" else None
    else:
        name, target = TASKS[task]
    item = {
        "name": name,
        "id": directory.name,
        "task": task,
        "generic": target,
        "seed": verified.get("seed"),
        "steps": verified.get("env_steps"),
        "updates": verified["updates"],
        "curve": [],
        "native": None,
        "warnings": [],
    }
    final = verified.get("nominal_final") or {}
    if not isinstance(final, dict) or final.get("actor") != "ema":
        final = {}
    if (
        nominal
        and nominal[-1]["v"] == final.get("return")
        and nominal[-1]["u"] == verified["updates"]
        and len(nominal) == verified.get("evaluations")
    ):
        item["curve"] = nominal
    if number(final.get("return")) and final.get("update") == verified["updates"]:
        item["nominal"] = final["return"]
        item["episodes"] = final.get("episodes")
        item["seconds"] = final.get("wall_s")
    original = optional(directory / "original.json")
    if not original:
        return item
    proof = original.get("provenance") or {}
    digest = verified.get("actor_sha256", "")
    trials = original.get("returns") or []
    if (
        original.get("task") == task
        and isinstance(digest, str)
        and re.fullmatch("[a-f0-9]{64}", digest)
        and isinstance(proof, dict)
        and proof.get("checkpoint_sha256") == digest
        and proof.get("update") == verified["updates"]
        and proof.get("actor") == "ema"
        and isinstance(trials, list)
        and trials
        and len(trials) == original.get("episodes") == 10
        and all(number(r) for r in trials)
        and number(original.get("mean_return"))
        and math.isclose(
            sum(trials) / len(trials), original["mean_return"], abs_tol=1e-7
        )
    ):
        item.update(
            native=original["mean_return"],
            trials=trials,
            hash=digest[:12],
            evalSeed=original.get("seed"),
            overflow="overflow encountered in exp" in original.get("warnings", []),
        )
    else:
        item["warnings"].append(
            "Original score withheld because the actor, episode count or return could not be verified."
        )
    return item


def transfer(directory, nominal, *, smoke=False):
    data = optional(directory / "native-curve.json")
    rows = []
    level = data.get("level", "")
    if not isinstance(level, str) or not re.fullmatch(r"[sml]/[A-Za-z0-9_-]+", level):
        return None
    for x in data.get("rows") or []:
        if (
            not isinstance(x, dict)
            or type(x.get("steps")) != int
            or not 0 < x["steps"] <= 256
            or x.get("level", level) != level
            or not number(x.get("score"))
            or type(x.get("update")) != int
        ):
            continue
        if x.get("event") not in {"goal", "hazard", "timeout"} or x.get("solved") != (
            x["event"] == "goal"
        ):
            continue
        rows.append(
            {
                "u": x["update"],
                "v": x["score"],
                "event": x["event"],
                "steps": x["steps"],
            }
        )
    if not rows or len({r["u"] for r in rows}) != len(rows):
        return None
    return {
        "name": level,
        "id": "CPU smoke" if smoke else directory.name,
        "smoke": smoke,
        "curve": nominal,
        "original": sorted(rows, key=lambda r: r["u"]),
    }


def procedural(src):
    root = src / "kinetix/random"
    hashes = optional(root / "digests.json")
    out = []
    for key in ("sfl-paper", "sfl-1m-envs"):
        for size in ("s", "m", "l"):
            relative = f"{key}-{size}/result.json"
            path = root / relative
            if relative not in hashes or not path.is_file():
                continue
            if sha(path) != hashes[relative]:
                raise ValueError(f"Procedural result digest mismatch for {key} {size}")
            row = optional(path)
            result = row["results"]
            n = row["level_count"]
            attempts = n * row["attempts_per_level"]
            wins = result["wins_by_level"]
            if not (
                row["agent"] == key
                and row["size"] == size
                and len(wins) == n
                and all(0 <= w <= row["attempts_per_level"] for w in wins)
                and sum(wins) == result["wins"]
                and math.isclose(result["solve_rate"], sum(wins) / attempts)
            ):
                raise ValueError("Procedural result totals disagree")
            out.append(
                {
                    "name": key,
                    "size": size.upper(),
                    "attempts": attempts,
                    "levels": n,
                    "solved": sum(w > 0 for w in wins),
                    "wins": sum(wins),
                    "card": row["card_target"],
                }
            )
    return out


def device_strip(root, name, row):
    """Only inline a matching mixed-control strip. No file links or PNG metadata."""
    run = row["run"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run):
        return None
    path = root / "modal" / run / "levels" / name / "mixed.png"
    try:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != row.get("camera_sha256"):
            return None
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as strip:
            if strip.size != (125 * row["frames"], 125):
                return None
            rgb = strip.convert("RGB")
            rgb.info.clear()
            dest = io.BytesIO()
            rgb.save(dest, "PNG")
            return base64.b64encode(dest.getvalue()).decode()
    except (OSError, ValueError):
        return None


def device(root):
    """Expose only checked public qualification fields, separately from learner runs."""
    data = optional(root / "device/summary.json")
    levels = data.get("levels")
    if not isinstance(levels, dict) or not levels:
        return None
    known = optional(Path("locks/inventory.json")).get("kinetix", [])
    allowed = {
        "consistent",
        "event switch",
        "unstable FD",
        "disagreement",
        "unused input",
    }
    rows = []
    for name in sorted(known):
        source = levels.get(name)
        row = {"name": name}
        rows.append(row)
        if not isinstance(source, dict):
            continue
        score = source.get("scoring")
        if (
            isinstance(score, dict)
            and all(
                type(score.get(k)) is int and score[k] >= 0
                for k in ("decisions", "wins", "hazards")
            )
            and 0 < score["decisions"] <= 384
            and score["wins"] + score["hazards"] <= 4
            and all(
                number(score.get(k)) and score[k] >= 0
                for k in ("entity_error", "reward_max_abs")
            )
        ):
            row["score"] = {
                k: score[k]
                for k in (
                    "decisions",
                    "wins",
                    "hazards",
                    "entity_error",
                    "reward_max_abs",
                )
            }
        controls, motion = source.get("controls"), source.get("motion")
        if not (
            isinstance(source.get("run"), str)
            and re.fullmatch(r"[a-zA-Z0-9_-]+", source["run"])
            and type(source.get("frames")) is int
            and 1 <= source["frames"] <= 9
            and type(source.get("changed")) is bool
            and type(source.get("sensitivity_check")) is bool
            and isinstance(source.get("warnings"), dict)
            and isinstance(controls, dict)
            and all(
                k in "012345" and len(k) == 1 and isinstance(v, str) and v in allowed
                for k, v in controls.items()
            )
            and isinstance(motion, dict)
            and all(
                isinstance(motion.get(engine), dict)
                and number(motion[engine].get("worst_p95"))
                and motion[engine]["worst_p95"] >= 0
                and type(motion[engine].get("event_match")) is bool
                for engine in ("mujoco", "jax2d")
            )
        ):
            continue
        row.update(
            frames=source["frames"],
            changed=source["changed"],
            warnings=bool(source["warnings"]),
            controls=controls,
            sensitivity=source["sensitivity_check"],
            strip=device_strip(root, name, source),
            motion={
                key: [motion[key]["worst_p95"], motion[key]["event_match"]]
                for key in ("mujoco", "jax2d")
            },
        )
    probes = [r for r in rows if "frames" in r]
    scores = [r["score"] for r in rows if "score" in r]
    if not probes and not scores:
        return None
    counts = {
        "levels": len(rows),
        "executed": len(probes),
        "rgb_frames": sum(r["frames"] for r in probes),
        "changed": sum(r["changed"] for r in probes),
        "sensitivity": sum(r["sensitivity"] for r in probes),
        "scored": len(scores),
        "decisions": sum(r["decisions"] for r in scores),
    }
    totals = data.get("totals", {})
    if not isinstance(totals, dict) or any(
        totals.get(k, v) != v for k, v in counts.items()
    ):
        return None
    return {"rows": rows, "totals": counts}


def disk_training(src, directory):
    """Keep a corrected training run separate from a baseline actor replayed on corrected physics."""
    comparison = optional(directory / "comparison.json")
    verified = optional(directory / "verified.json")
    drift = optional(src / "drift" / directory.name / "drift.json")
    models = [r.get("contact_xml") for r in (verified, comparison, drift)]
    if not any(models):
        return False
    digest = models[0]
    if (
        not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or comparison.get("contact_xml") != digest
        or (drift and drift.get("contact_xml") != digest)
        or comparison.get("task") != verified.get("task")
        or comparison.get("final", {}).get("actor_sha256")
        != verified.get("actor_sha256")
    ):
        raise ValueError("Training and replay contact models or final actors differ")
    return True


H4_RUNS = {
    "transfer-h4-001": ("L4", "baseline training"),
    "transfer-h4-matched-001": ("L40S", "stock control"),
    "transfer-h4-disk-001": ("L40S", "corrected training"),
}


def h4_label(root, directory, entry):
    """Label the training hardware independently of any paired replay devices."""
    job = directory.name
    hardware, label = H4_RUNS[job]
    verified = optional(directory / "verified.json")
    reservation = optional(root / "modal" / job / "reservation.json")
    if not verified or not reservation:
        return None
    if (
        entry["name"] != "s/h4_thrust_aim"
        or verified["seed"] != 0
        or verified["unique_starts"] != 1
        or reservation["plan"]["jobs"][0]["gpu"] != hardware
        or entry["disk"] != (job == "transfer-h4-disk-001")
    ):
        raise ValueError(f"H4 training conditions differ for {job}")
    return f"{hardware} · {label}"


def solved_levels(metrics):
    """The five attempts repeat a deterministic actor on each procedural scene."""
    wins = metrics["wins_by_level"]
    if (
        len(wins) != 512
        or any(w not in (0, 5) for w in wins)
        or sum(wins) != metrics["wins"]
    ):
        raise ValueError("Unexpected deterministic procedural results")
    return wins.count(5)


def sampled_levels(root, job, spec, digest, active):
    size = spec["level"][0]
    folder = root / "procedural" / size
    panel = optional(folder / "panel.json")
    if not panel:
        return {}
    if (
        panel["protocol"] != digest
        or panel["size"] != size
        or panel["sampler"]["attempts_per_level"] != 5
        or panel["sampler"]["level_count"] != 512
    ):
        raise ValueError("Procedural evaluation protocol mismatch")
    result = {}
    for stage in ("initial", "final"):
        row = optional(folder / job / (stage + ".json"))
        if not row or job + "/" + stage not in panel["results"]:
            continue
        checkpoint = spec["checkpoints"][stage]
        if (
            row["panel"] != panel["sample"]
            or row["actor"] != checkpoint["sha256"]
            or row["update"] != checkpoint["update"]
        ):
            raise ValueError("Procedural actor or sample mismatch")
        result[stage] = solved_levels(row["metrics"])
    controls = optional(root / "controls" / (size + ".json"))
    if controls and "final" in result:
        control = controls["scores"][job + "/source"]
        noop = controls["scores"]["noop"]
        if (
            controls["sample"] != panel["sample"]
            or controls["size"] != size
            or control["actor"] != spec["checkpoints"]["final"]["sha256"]
            or control["job"] != job
            or control["channels"] != active
            or noop["channels"]
        ):
            raise ValueError("Procedural control mismatch")
        result["source"] = solved_levels(control["metrics"])
        result["noop"] = solved_levels(noop["metrics"])
    return result


def cross_level(src):
    """Publish per-actor counts only. Never pool actors or pick one per level."""
    rows = []
    base = src / "cross-level"
    for root, jobs in (
        (base, [*H4_RUNS, "transfer-wheel-001", "transfer-arm-001"]),
        (base / "large", ["transfer-large-001"]),
    ):
        lock = optional(root / "protocol.json")
        summary = optional(root / "summary.json")
        if not lock or not summary:
            continue
        digest = sha(root / "protocol.json")
        commands = optional(root / "commands/results.json")
        if summary["protocol_sha256"] != digest or (
            commands and commands["summary"] != sha(root / "summary.json")
        ):
            raise ValueError("Cross-level protocol or command panel mismatch")
        for job in jobs:
            if job not in summary["runs"]:
                continue
            spec, run = lock["runs"][job], summary["runs"][job]
            source = spec["level"]
            outside = {
                name: case
                for name, case in run["cases"].items()
                if not case["training"]
            }
            won = [
                name
                for name, case in outside.items()
                if case["final"]["event"] == "goal"
            ]
            disjoint = [name for name in won if not outside[name]["shared"]]
            if (
                set(run["cases"]) - outside.keys() != {source}
                or len(outside) != run["outside_levels"]
                or sorted(won) != sorted(run["outside_wins"])
                or sorted(disjoint) != sorted(run["disjoint_wins"])
            ):
                raise ValueError("Cross-level outside-training panel mismatch")
            restricted = None
            if commands:
                restricted = sum(
                    commands["cases"][name]["restricted"][job]["won"]
                    for name in outside
                )
            label = H4_RUNS[job][1] if job in H4_RUNS else "stock training"
            rows.append(
                {
                    "id": job,
                    "name": source,
                    "training": spec["gpu"] + " · " + label,
                    "count": len(outside),
                    "initial": sum(
                        case["initial"]["event"] == "goal" for case in outside.values()
                    ),
                    "final": len(won),
                    "source": restricted,
                    "disjoint": disjoint,
                    "unshared": sum(not case["shared"] for case in outside.values()),
                    "random": sampled_levels(root, job, spec, digest, run["active"]),
                }
            )
    return rows


def transfer_hardware(root, entry):
    run = root / "modal" / entry["id"]
    jobs = optional(run / "reservation.json").get("plan", {}).get("jobs", [])
    if not jobs:
        return
    job, = jobs
    receipt = optional(run / "receipt.json")
    gpu = job.get("gpu")
    if (
        gpu not in {"L4", "L40S", "H100"}
        or receipt.get("gpu", gpu) != gpu
        or job.get("task", entry["name"]) != entry["name"]
    ):
        raise ValueError("Unexpected transfer training device or scene")
    last = entry["original"][-1]["u"]
    partial = receipt.get("status") != "completed" or last != 24414
    entry["device"] = gpu + (" · partial" if partial else "")
    entry["partial"] = partial


def ppo_measurement(point, actor):
    if (
        point["sha256"] != actor["params_sha256"]
        or point["decisions"] != actor["decisions"]
        or point["update"] != actor["update"]
        or type(point["wins"]) is not int
        or not 0 <= point["wins"] <= 20
        or not math.isclose(point["wins"] / 20, point["episode_solve_rates"], abs_tol=1e-6)
        or not 1 <= point["episode_lengths"] <= 256
        or not number(point["episode_returns"])
    ):
        raise ValueError("Unmatched Cartpole PPO checkpoint")
    return {
        "wins": point["wins"],
        "return": point["episode_returns"],
        "length": point["episode_lengths"],
    }


PPO_TASKS = (
    ("Cartpole", "l/h4_cartpole"),
    ("Hopper", "l/mjc_hopper"),
    ("Walker", "l/mjc_walker"),
    ("HalfCheetah", "l/mjc_half_cheetah"),
)


def cartpole_run(root, profile, job=None, score_job=None, *, level=PPO_TASKS[0][1], single=False):
    from scripts.native_ppo_score_collect import verify

    dirs = root / "official"
    training = (root / "modal" / job if job else
                dirs / "families/ppo" / ("first-" + profile))
    results = dirs / "results" / job if job else training
    original = optional(results / "original.json")
    update = optional(training / "update.json")
    receipt = optional(training / "receipt.json") if job else {}
    if job and receipt.get("status") != "completed":
        return None
    scored = (
        score_job and (results / "simulator.json").is_file()
        and optional(root / "modal" / score_job / "receipt.json").get("status") == "completed"
    )
    if not update or not (original or scored) or (not single and (not original or (score_job and not scored))):
        return None
    if original and (
        original["update_sha256"] != sha(training / "update.json")
        or original["original_runtime"] != "Kinetix Jax2D"
        or original["profile"] != profile or original["level"] != level
        or original["evaluation_seed"] != 1 or original["steps"] != 256
        or original["attempts"] != 20 or original["dense_reward_scale"] != (0.1 if profile == "matched" else 0.2)
        or original["source"] != update["source"]
    ):
        raise ValueError("Unexpected original PPO evaluation protocol")
    if (
        update["profile"] != profile or update["level"] != level
        or update["num_steps"] * update["num_train_envs"] != 131072
        or not update["rng_verified"] or update["schedule_updates"] != 81920
        or update["source"] != ("nablaengine" if score_job else "original")
    ):
        raise ValueError("Unexpected PPO training protocol")
    points = update["checkpoints"]
    if scored:
        score = root / "modal" / score_job
        simulator = verify(score, root)
        if (simulator["source_run"] != job or simulator["level"] != level or
            sha(score / "evaluation.json") != sha(results / "simulator.json")):
            raise ValueError("Mismatched frozen simulator run")
        compared = simulator["checkpoints"]
    else:
        compared = [None] * len(points)
    rows = []
    history = update.get("history", [])
    for actor, upstream, native in zip(points, original.get("checkpoints", [None]*len(points)), compared, strict=True):
        n = actor["update"]
        if (actor["params_sha256"] != sha(training / f"model-{n}.msgpack")
            or actor["optimizer_steps"] != 256 * n or actor["decisions"] != n * 131072
            or (history and n and history[n - 1]["update"] != n)):
            raise ValueError("Invalid PPO actor or timing")
        rows.append({
            "u": n, "hash": actor["params_sha256"][:12], "decisions": actor["decisions"],
            "seconds": history[n - 1]["elapsed_seconds"] if history and n else n * update["step_seconds"],
            "original": ppo_measurement(upstream, actor) if original else None,
            "engine": ppo_measurement(native, actor) if native else None,
        })
    result = {
        "id": job or "first-" + profile,
        "rows": rows,
        "compile": update["compile_seconds"],
        "sync": history[-1]["update_seconds_total"] if history else update["step_seconds"],
    }
    if job:
        evaluation = optional(training / "evaluation.json")
        settings = optional(training / "effective.json")
        if receipt["gpu"] not in {"L4", "L40S", "H100"} or evaluation["platform"] != "NVIDIA " + receipt["gpu"]:
            raise ValueError("Unexpected PPO hardware")
        result.update(call=receipt["seconds"], gpu=receipt["gpu"], jax=update["jax"],
                      backend=update["source"], version=evaluation.get("engine"),
                      seed=settings["seed"], level=level)
        if history and (
            len(history) != rows[-1]["u"]
            or not math.isclose(sum(h["step_seconds"] for h in history), result["sync"])
            or not result["sync"] <= rows[-1]["seconds"] <= result["call"]
        ):
            raise ValueError("Inconsistent PPO timing")
    return result


def ppo_prefix(root, job, level, score_job=None, *, single=True):
    run = cartpole_run(root, "matched", job, score_job, level=level, single=single)
    if not run:
        return None
    directory = root / "modal" / job
    receipt = optional(directory / "receipt.json")
    data = optional(directory / "update.json")
    evaluation = optional(directory / "evaluation.json")
    done = data.get("completed_updates", data["stop_update"])
    files = receipt["hashes"]
    if (
        receipt["protocol_violation"] or receipt["returncode"] != 0
        or run["seed"] != 0
        or data["platform"] != "gpu" or data["jax"] != ("0.12.0.1" if score_job else "0.9.0")
        or not 1 <= done <= data["stop_update"] == 762
        or (done not in (1, 762) and done % 64 != 0)
        or data.get("budget_exhausted", False) != (done < 762)
        or [r["u"] for r in run["rows"]] != sorted({0, 1, done, *range(64, done, 64)})
        or len(data["history"]) != done
        or evaluation["backend"] != ("nabla_cuda" if score_job else "jax2d")
        or evaluation["task"] != level or evaluation["check"] != job.rsplit("-", 1)[0]
        or (score_job and evaluation.get("engine") != "1.0.5")
        or evaluation["updates"] != done or evaluation["decisions"] != done * 131072
        or evaluation["optimizer_steps"] != done * 256
        or evaluation["update_sha256"] != files["update.json"]
        or evaluation["effective_sha256"] != files["effective.json"]
        or any(files[k] != sha(directory / k) for k in ("evaluation.json", "update.json", "effective.json"))
        or any(files[f"model-{p['update']}.msgpack"] != p["params_sha256"] for p in data["checkpoints"])
    ):
        raise ValueError("Unmatched PPO training run")
    return {**run, "partial": done < 762}


def original_prefix(root, native, index=1):
    """Compare only policies scored in Jax2D at the same decision counts."""
    job = f"kinetix-jax2d-prefix-{index:03}"
    run = ppo_prefix(root, job, PPO_TASKS[index - 1][1])
    if not run or not native:
        return run
    if sha(root / "modal" / job / "effective.json") != sha(root / "modal" / native["id"] / "effective.json"):
        raise ValueError("Unmatched original PPO training control")
    decisions = {r["decisions"] for r in native["rows"]}
    common = [row for row in run["rows"] if row["decisions"] in decisions]
    return {**run, "common": common}


def ppo_task(root, index, *, single=True):
    title, level = PPO_TASKS[index - 1]
    native = ppo_prefix(root, f"kinetix-ppo-prefix-{index:03}", level,
                        f"kinetix-ppo-score-{index+1:03}", single=single)
    if not single and not native:
        return None
    original = original_prefix(root, native, index)
    if not (native or original):
        return None
    runs = [
        cartpole_run(root, "upstream"),
        cartpole_run(root, "matched"),
        cartpole_run(root, "matched", "kinetix-ppo-first-002", "kinetix-ppo-score-001"),
    ] if index == 1 and native else []
    if any(r and [p["u"] for p in r["rows"]] != [0, 1] for r in runs):
        raise ValueError("Unexpected PPO checkpoint grid")
    return {**(native or original), "title": title, "first": [r for r in runs if r],
            "control": original if native else None}


def cartpole_ppo(root):
    return ppo_task(root, 1, single=False)


def cartpole_retention(src):
    """Publish only the audited offline branching experiment, never arbitrary archive fields."""
    root = src / "families"
    report = root / "retention/branch.json"
    evidence = root / "retention/cartpole.json"
    motion = root / "cartpole/motion/motion.svg"
    curve = src / "results/transfer-cartpole-001/native-curve.json"
    if not all(p.is_file() for p in (report, evidence, motion, curve)):
        return None
    # The interpretation in the page describes these exact trials and illustration.
    if (sha(report) != "35f2f9030bf5f3fab426354318f34a5bc8492cceddc72d4381263f4698dee8b8"
        or sha(motion) != "2133eb540db0578c59a11b4f227cf6f0df3b3f20b18b955432b7bd3751c7756e"):
        return None
    trial = optional(report)
    if trial["evidence"] != sha(evidence) or optional(evidence).get("manifest") != sha(curve):
        return None
    return {
        "plot": "data:image/svg+xml;base64," + base64.b64encode(motion.read_bytes()).decode(),
        "prefixes": {u: [[r["event"], r["steps"], r["score"]] for r in trial["handoffs"]
                         if r["base"] == u] for u in (1220, 2440)},
        "components": [[r[k] for k in ("network", "mean", "variance", "event", "steps")]
                       for r in trial["factorial"]],
    }


def build(root=Path("reports")):
    root = Path(root)
    src = root / "official"
    refs = optional(src / "nabla/audit.json").get("references", {})
    frozen = optional(src / "kinetix/evidence.json").get("agents", {})
    scores = []
    for key in ("sfl-paper", "sfl-1m-envs"):
        all_scores = frozen.get(key, {}).get("scores", {})
        if all(k in all_scores for k in ("all", "s", "m", "l")):
            scores.append(
                {
                    "name": key,
                    "results": {
                        k: {
                            field: all_scores[k][field]
                            for field in (
                                "original",
                                "port",
                                "attempts",
                                "original_wins",
                                "port_wins",
                                "levels",
                                "checkpoint_card",
                                "levels_over_five_points",
                            )
                        }
                        for k in ("all", "s", "m", "l")
                    },
                }
            )
    dmc = []
    transfers = []
    for directory in sorted((src / "results").glob("*")):
        if not directory.is_dir() or not re.fullmatch("[a-zA-Z0-9_-]+", directory.name):
            continue
        nominal = curve(
            root / "modal" / directory.name / "bench/eval_bench_nominal.json"
        )
        if directory.name.startswith("transfer-"):
            entry = transfer(directory, nominal)
            if entry:
                entry["disk"] = disk_training(src, directory)
                if directory.name in H4_RUNS:
                    entry["training"] = h4_label(root, directory, entry)
                else:
                    transfer_hardware(root, entry)
                entry["playback"] = playback(src, directory)
                transfers.append(entry)
        else:
            item = bench(directory, optional(directory / "verified.json"), nominal)
            if item:
                dmc.append(item)
    for task, (name, generic) in TASKS.items():
        if not any(row["task"] == task for row in dmc):
            dmc.append(
                {
                    "task": task,
                    "name": name,
                    "generic": generic,
                    "curve": [],
                    "warnings": [],
                }
            )
    for row in dmc:
        task = row["task"]
        paper = refs.get("paper_table_26_manual", {}).get(task, {})
        row.update(
            fixed=paper.get("fixed_mean_sd"),
            tuned=paper.get("tuned_mean_sd"),
            preview=LOCOMOTION[task][1] if task in LOCOMOTION else refs.get("preview_original_dmc", {})
            .get(task, {})
            .get("evaluation", {})
            .get("mean_return"),
        )
    order = {job: i for i, job in enumerate(H4_RUNS)}
    transfers.sort(key=lambda r: (order.get(r["id"], len(order)), r["id"]))
    smoke = src / "bridge/learner"
    bridge = transfer(
        smoke / "native", curve(smoke / "cli/eval_bench_nominal.json"), smoke=True
    )
    if bridge:
        transfers.append(bridge)
    return {
        "dmc": sorted(
            dmc, key=lambda r: (not bool(r.get("curve")), [*TASKS, *LOCOMOTION].index(r["task"]))
        ),
        "transfer": transfers,
        "cartpole": ppo_task(root, 1),
        "retention": cartpole_retention(src),
        "ppoTasks": [p for i in range(2, len(PPO_TASKS)+1) if (p := ppo_task(root, i))],
        "cross": cross_level(src),
        "frozen": scores,
        "procedural": procedural(src),
        "device": device(root),
    }


def render(payload):
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return TEMPLATE.read_text().replace("__PUBLIC_RESULTS__", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/official.html"))
    args = parser.parse_args()
    result = build()
    args.out.write_text(render(result))
    print(
        sum(bool(r["curve"]) for r in result["dmc"]),
        "benchmark curves,",
        len(result["transfer"]),
        "Kinetix runs",
    )
