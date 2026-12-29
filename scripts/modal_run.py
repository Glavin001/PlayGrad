"""Audit an immutable PlayGrad bundle and submit at most one ephemeral GPU call."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
import time

# https://modal.com/pricing, 2026-12-27. Includes the four physical cores and 16 GiB.
RATES = {gpu: per_second + 4*.0000131 + 16*.00000222
         for gpu, per_second in (("L4",.000206), ("L40S",.000553), ("H100",.001192))}
SM90_TASKS = ("l/mjc_walker", "l/mjc_half_cheetah")
RATE = RATES["L4"]
RESERVE = 1.0
MAX_USD = 30
MAX_RESULT = 96*1024**2
DENSE = ("dense-ppo","dense-shac","dense-nablapo","dense-lr","family-dense-nablapo","family-dense-shac","family-dense-ppo")
MAX_CONCURRENT = 3
# Only original probes predating substep recording, excluding the already
# recaptured one-wheel car. The authoritative duplication check is under lock.
TAPE_SOURCES = {
    "m/arm_left": "families-probe-001", "l/h4_cartpole": "families-probe-001",
    "l/gears": "families-probe-002", "l/chain_lander": "families-probe-002",
    "l/mjc_hopper": "families-probe-002", "l/hard_pinball": "families-probe-002",
}
PHYSICS = ("family-probe","family-tape")
CANDIDATE_BENCH = ("box-windows", "sensor-replay", "sensor-layers")
STATIC_CHECKS = ("joint-static", "joint-profile")
JOINT_CHECKS = ("joint-replay", *STATIC_CHECKS)
KINETIX_PPO = ("kinetix-jax2d-prefix", "kinetix-ppo-first", "kinetix-ppo-prefix", "kinetix-ppo-score")
BENCH = ("hopper-replay","frozen-family",*KINETIX_PPO,"boundary-control",*CANDIDATE_BENCH,"boundary-transfer","bench-official","bench-transfer","engine-quick","boundary-replay",*JOINT_CHECKS)
FAMILY_SCENES = ("l/h4_cartpole", "l/mjc_hopper", "l/mjc_walker", "l/mjc_half_cheetah",
                 "l/hard_cartpole_thrust", "l/hard_cartpole_wheels", "l/mjc_hopper_easy",
                 "l/mjc_walker_easy", "l/mjc_half_cheetah_easy")
STRUGGLE_SCENES = ("l/h2_car_ramp", "l/h6_lorry", "l/lever_puzzle", "l/rail", "l/grasp_hard", "s/h9_explode_then_thrust_over",
                   "l/car_swing_around", "l/h15_swing_up", "l/car_launch")
THRUSTER_SCENES = ("m/h16_thrustcontrol_right",)
TASKS = {**{k: ("s/h2_one_wheel_car", "m/arm_left") for k in JOINT_CHECKS},
         "hopper-replay": ("l/mjc_hopper",),
         "frozen-family": ("l/mjc_walker", "l/mjc_half_cheetah"),
         **{k: FAMILY_SCENES[:4] for k in KINETIX_PPO if k != "kinetix-ppo-first"},
         "kinetix-ppo-first": ("l/h4_cartpole",),
         "box-windows": ("half-cheetah",),
         "sensor-replay": ("l/h6_lorry",),
         "sensor-layers": ("kinetix-74",),
         "boundary-control": ("s/h4_thrust_aim",),
         "boundary-transfer": ("s/h4_thrust_aim",),
         "boundary-replay": ("s/h4_thrust_aim",),
         "engine-quick": ("forest-quick",),
         "bench-official": ("cartpole-swingup", "cartpole-swingup_sparse", "cheetah-run", "hopper-hop", "hopper-stand",
                            "walker-walk", "walker-run", "walker-stand", "brax-halfcheetah", "brax-hopper", "brax-walker2d"),
         "bench-transfer": ("s/h4_thrust_aim", "s/h2_one_wheel_car", "m/arm_left", "l/h16_thruster_goal", *FAMILY_SCENES, *STRUGGLE_SCENES, *THRUSTER_SCENES)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def validate_tape_levels(levels):
    if not 1 <= len(levels) <= 4 or len(set(levels)) != len(levels) or set(levels) - TAPE_SOURCES.keys():
        raise ValueError("Use one to four unique early models missing substep tapes")


def check_tape_sources(ledger, plan):
    """Require the original completed, matching probe and no previous device recording."""
    levels = plan["jobs"][0]["levels"]
    validate_tape_levels(levels)
    for level in levels:
        previous = ledger / TAPE_SOURCES[level]
        receipt_path = previous / "receipt.json"
        relative = f"levels/{level}/family.json"
        source = previous / relative
        manifest = f"runs/families/{level}/manifest.json"
        if not receipt_path.is_file() or not source.is_file():
            raise RuntimeError(f"Missing original probe for {level}")
        receipt = json.loads(receipt_path.read_text())
        probe = json.loads(source.read_text())
        if (receipt["status"] != "completed" or receipt.get("protocol_violation")
                or receipt["hashes"].get(relative) != digest(source)
                or not probe["completed"] or probe["level"] != level or probe["actual_backend"] != "nabla_cuda"
                or probe["manifest_sha256"] != plan["files"][manifest] or "native_replay" in probe):
            raise RuntimeError(f"Unverified original probe for {level}")
        if any(ledger.glob(f"*/levels/{level}/decisions.npz")):
            raise RuntimeError(f"Duplicate physics tape: {level}")


def check_sensor_source(ledger, plan):
    """Replay only the original completed lorry camera. Never submit a second attempt."""
    spec = plan["official"]
    previous = ledger/"kinetix-check-07"
    receipt = json.loads((previous/"receipt.json").read_text())
    cache = json.loads((previous/"cache.json").read_text())
    if (receipt["status"] != "completed" or receipt["protocol_violation"]
            or cache[spec["library"]] != spec["sha256"]):
        raise ValueError("Missing original sensor evidence")
    for filename, key in (("mixed.png","strip_sha256"), ("family.json","archive")):
        rel = "levels/l/h6_lorry/" + filename
        if not spec[key] == receipt["hashes"][rel] == digest(previous/rel):
            raise ValueError("Camera source changed")
    for path in ledger.glob("*/reservation.json"):
        if json.loads(path.read_text())["plan"]["jobs"][0].get("check") == "sensor-replay":
            raise RuntimeError("Duplicate sensor replay")


def check_layers(spec):
    """Pin the archive index, packed poses and independently scored CPU RGB."""
    def signature(mapping):
        return hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()
    if (spec.get("check") != "sensor-layers" or spec.get("source_layers") is not True
            or spec.get("frames") != 666 or spec.get("task") != "kinetix-74"
            or spec.get("poses") != "c3faf76091b50d2c18ff2871aa359447046ec1cefa277d7e35271dd02d84137f"
            or signature(spec.get("archives")) != "40d29a659bbb4fd470c00b35de73bf47b275234afd262b6d038156e8593a598b"
            or signature(spec.get("expected")) != "d5ff7c1ad60b961e75b8d99d784d6e199d4b57f76dbff6826e97ff0af2dd179b"):
        raise ValueError("Expected 666 independently scored source-layer poses")


def check_layer_sources(ledger, plan):
    spec = plan["official"]
    check_layers(spec)
    for path in ledger.glob("*/reservation.json"):
        if json.loads(path.read_text())["plan"]["jobs"][0].get("check") == "sensor-layers":
            raise RuntimeError("Duplicate source-layer replay")
    for name, (run, strip, trace) in spec["archives"].items():
        previous = ledger/run
        receipt = json.loads((previous/"receipt.json").read_text())
        if (receipt["status"] != "completed" or receipt["protocol_violation"]
                or json.loads((previous/"cache.json").read_text())[spec["library"]] != spec["sha256"]):
            raise ValueError("Invalid source-layer archive")
        for filename, expected in (("mixed.png", strip), ("family.json", trace)):
            rel = f"levels/{name}/{filename}"
            if not expected == receipt["hashes"][rel] == digest(previous/rel):
                raise ValueError(f"Camera source changed for {name}")


def verify(root, plan, *, recovery=None):
    launcher = digest(Path(__file__))
    if recovery is not None:
        if (recovery/"receipt.json").exists():
            raise FileExistsError("Already collected")
        if json.loads((recovery/"reservation.json").read_text())["plan"] != plan:
            raise ValueError("Recovery plan differs from recorded reservation")
        launcher = json.loads((recovery/"launcher.json").read_text())["sha256"]
    manifest = json.loads((root/"bundle.json").read_text())
    if (plan["provider"] != "modal" or not plan["dry_run"] or
        digest(root/"bundle.json") != plan["bundle_sha256"] or
        any(plan[k] != manifest[k] for k in ("files","base_revision","source_sha256"))):
        raise ValueError("Plan does not match the approved bundle")
    job, = plan["jobs"]
    family_bench = job["check"] == "bench-official" and job.get("task") in TASKS["bench-official"][3:]
    gpu = job["gpu"] if family_bench or job["check"] in ("bench-transfer","boundary-transfer","boundary-control",*JOINT_CHECKS) else "L4"
    if job["check"] in ("boundary-control",*JOINT_CHECKS) and gpu != "L40S":
        raise ValueError("Hardware must match the L40S transfer run")
    if gpu not in RATES:
        raise ValueError("Unsupported GPU")
    if gpu == "H100" and (job["check"] != "bench-transfer" or job["task"] not in SM90_TASKS):
        raise ValueError("H100 is only supported for the two stock locomotion transfers")
    limits = dict(gpu=gpu, cpu=4, memory_mib=16384, max_calls=1, max_gpu_seconds=600,
                  retries=0, timeout=590, startup_timeout=120, work_cutoff=540,
                  publication_cutoff=575, reservation_usd=RESERVE)
    if job["check"] not in (*DENSE,*BENCH,"integration-smoke","matched-ppo","matched-nablapo","native-ppo","native-shac","native-nablapo","matched-shac","control-score","family-planar",*PHYSICS,"family-train","family-windows","edge-probe","ppo-replay","critic-replay","critic-lr","critic-precision") or (
            (job["engine"] == "control" and (job["check"] in CANDIDATE_BENCH or job["check"] not in ("integration-smoke","control-score",*BENCH))) or
            (job["engine"] == "candidate" and job["check"] not in CANDIDATE_BENCH and job["check"] in ("control-score",*BENCH))):
        raise ValueError("Unsupported check")
    if job["engine"] not in ("control","candidate") or any(job[k] != v for k,v in limits.items()):
        raise ValueError("Unsafe job settings")
    if (job["check"] in BENCH) != ("official" in manifest):
        raise ValueError("Official benchmark mismatch")
    if job["check"] in BENCH:
        spec = manifest["official"]
        if gpu == "H100":
            if (spec.get("arch") != "sm_90"
                    or not re.fullmatch(r"libdk_g1_sm_90_[0-9a-f]{20}\.so", spec["library"])):
                raise ValueError("Hopper GPU requires a dedicated sm_90 engine")
        elif spec.get("arch", "sm_89") != "sm_89":
            raise ValueError("Unexpected benchmark architecture")
        if job["check"] == "bench-transfer" and job["task"] in FAMILY_SCENES:
            if (not spec.get("frozen_feedback") or "scripts/bench_worker.py" not in manifest["files"]
                    or any(k.startswith("playgrad/planar") for k in manifest["files"])):
                raise ValueError("Expected stock engine with independent frozen feedback")
        if job["check"] in JOINT_CHECKS:
            specialized = job["check"] in STATIC_CHECKS
            cpu = json.loads((root/"preflight.json").read_text())
            sources = dict(zip(TASKS["joint-replay"], ("transfer-wheel-001", "transfer-arm-001")))
            if (spec["check"] != job["check"] or spec["source"] != sources.get(job["task"])
                    or cpu["status"] != "completed" or cpu["returncode"] != 0 or not cpu["finite"] or not cpu["speed"]
                    or cpu["inputs"] != {k:v for k,v in manifest["files"].items() if k != "preflight.json"}
                    or [row["update"] for row in spec["checks"]] != [*range(0,24414,1220),24414]
                    or set(spec["models"]) != ({"coupled"} if specialized else {"stock","coupled"})
                    or {v["library"]:v["sha256"] for v in spec["models"].values()} != spec["libraries"]
                    or len(spec["libraries"]) != (1 if specialized else 2) or any(
                        b["version"] != "1.0.5" or b["name"] != job["task"] or b["mode"] != k
                        or b["library"] != f"libdk_g1_sm_89_{b['key']}.so" for k,b in spec["models"].items())):
                raise ValueError("Invalid supervised joint replay")
            if specialized and (spec.get("comparison") != spec["source"].replace("transfer-", "joint-")
                    or "playgrad/planar_static.py" not in manifest["files"]
                    or not cpu.get("comparison",{}).get("baseline_gradient")):
                raise ValueError("Missing static solver or baseline")
            if job["check"] == "joint-profile" and (not cpu.get("profile") or
                    not {"scripts/planar_profile.py","scripts/planar_components.py"} <= manifest["files"].keys()):
                raise ValueError("Missing component profile")
        if job["check"] == "sensor-layers":
            check_layers(spec)
            cpu = json.loads((root/"preflight.json").read_text())
            if (cpu.get("status") != "completed" or cpu.get("returncode") != 0
                    or cpu.get("official") != digest(root/"official.json")
                    or cpu.get("worker") != digest(root/"scripts/gpu_worker.py")
                    or cpu.get("rgb") != spec["expected"] or cpu.get("cache") != spec["sha256"]
                    or any(spec[key] != manifest["files"].get(path) for key, path in
                           (("poses", "poses.npz"), ("scenes", "scenes.json"), ("engine_py", "playgrad/engine.py")))):
                raise ValueError("Invalid source-layer CPU preflight")
        if job["check"] == "sensor-replay" and (
                spec.get("check") != "sensor-replay" or spec.get("frames") != 9 or
                spec.get("source_run") != "kinetix-check-07" or spec.get("floor_last") is not True or
                spec.get("poses") != manifest["files"].get("poses.npy") or
                spec.get("poses") != "b0bc85c3d0c554bcf2b56df4ccd63bed33f076768bedd66aa743a7344410937a" or
                spec.get("strip_sha256") != "2ba75a58c57942dc3a35e3f6f9dd19b21b568c7911c36e58440f133e169efbee"):
            raise ValueError("Expected the nine recorded lorry poses")
        if ("contact_xml" in spec) != (job["check"]=="boundary-transfer"):
            raise ValueError("Wrong boundary transfer model")
        if (job.keys() != limits.keys() | {"engine","check","task","projected_usd"}
                or job["task"] not in TASKS[job["check"]]
                or spec["task"] != job["task"] or spec != plan.get("official")
                or spec["launcher"] != launcher
                or spec.get("gpu", "L4") != gpu or job["projected_usd"] != round(600*RATES[gpu], 6)
                or any(json.loads((root/"official.json").read_text()).get(k) != v for k,v in spec.items())):
            raise ValueError("Unexpected benchmark controls")
    if (job["check"]=="critic-precision") != manifest.get("critic_precision",False):
        raise ValueError("Frozen snapshot bundle mismatch")
    if (job["check"] in ("critic-replay","critic-lr")) != manifest.get("critic_replay",False):
        raise ValueError("Critic replay bundle mismatch")
    if (job["check"]=="ppo-replay") != manifest.get("ppo_replay",False):
        raise ValueError("PPO replay bundle mismatch")
    if (job["check"]=="family-planar") != manifest.get("planar",False):
        raise ValueError("Planar probe bundle mismatch")
    if (job["check"]=="family-windows") != manifest.get("family_windows",False):
        raise ValueError("Gradient window bundle mismatch")
    if (job["check"] in DENSE)!=manifest.get("dense",False):
        raise ValueError("Dense bundle mismatch")
    if job["check"] in DENSE and job.get("seed") not in (90,92,93,94):
        raise ValueError("Invalid development seed")
    if (job["check"]=="family-tape") != manifest.get("family_tape",False):
        raise ValueError("Tape bundle mismatch")
    levels = job.get("levels",[])
    if job["check"] == "family-tape":
        validate_tape_levels(levels)
    if (levels != manifest.get("levels",[]) or len(levels) > 8 or
            any(not re.fullmatch("[sml]/[a-z0-9_]+", x) for x in levels)
            or bool(levels) != job["check"].startswith("family-")
            or (job["check"]=="family-planar" and len(levels)>3)
            or (job["check"]=="family-windows" and len(levels)>4)
            or len(set(levels)) != len(levels)
            or (job["check"] in ("family-train","family-dense-nablapo","family-dense-shac","family-dense-ppo")) != manifest.get("family_training",False)
            or (manifest.get("family_training") and len(levels)!=1)):
        raise ValueError("Invalid staged model list")
    files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() or p.is_symlink()}
    if files != {*manifest["files"], "bundle.json"}:
        raise ValueError("Unexpected files")
    for name, expected in manifest["files"].items():
        p = root/name
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) or digest(p) != expected:
            raise ValueError("Input changed: "+name)
    return job


def check_boundary_control(ledger, plan):
    """One stock H4 control, on the hardware used for the disk treatment."""
    job, = plan["jobs"]
    if job["task"] != "s/h4_thrust_aim" or job["gpu"] != "L40S":
        raise ValueError("Wrong matched task or GPU")
    for name, check, chip in (("transfer-h4-001", "bench-transfer", "L4"),
                              ("transfer-h4-disk-001", "boundary-transfer", "L40S")):
        folder = ledger/name
        prior = json.loads((folder/"reservation.json").read_text())["plan"]
        receipt = json.loads((folder/"receipt.json").read_text())
        earlier, = prior["jobs"]
        if (earlier["check"] != check or earlier["task"] != job["task"] or earlier["gpu"] != chip
                or receipt["status"] != "completed" or receipt["protocol_violation"]
                or receipt["hashes"]["bench/config.json"] != digest(folder/"bench/config.json")
                or prior["official"]["revision"] != plan["official"]["revision"]):
            raise ValueError("Invalid hardware comparison source")
        if check == "bench-transfer":
            if any(prior["official"][k] != plan["official"][k] for k in ("library", "sha256")):
                raise ValueError("Hardware control must use the original stock library")
        else:
            # The routing wrapper is the only code difference. The contact adapter
            # itself is packaged in both bundles, but only used by the treatment.
            ignored = {"official.json", "scripts/gpu_worker.py"}
            def core(p):
                return {k:v for k,v in p["files"].items() if k not in ignored}
            if core(prior) != core(plan):
                raise ValueError("Hardware control source drift")


def check_joint_source(ledger, plan):
    """Only replay the 22 EMA snapshots against the exact original transfer library."""
    spec = plan["official"]
    job, = plan["jobs"]
    folder = ledger/spec["source"]
    original = json.loads((folder/"reservation.json").read_text())["plan"]
    receipt = json.loads((folder/"receipt.json").read_text())
    prior, = original["jobs"]
    if job["check"] in STATIC_CHECKS:
        expected = spec["source"].replace("transfer-", "joint-")
        if spec["comparison"] != expected or expected not in ("joint-wheel-001","joint-arm-001"):
            raise ValueError("Unexpected comparison")
        previous = ledger/expected
        prev_plan = json.loads((previous/"reservation.json").read_text())["plan"]
        old = prev_plan["official"]
        prev_receipt = json.loads((previous/"receipt.json").read_text())
        if (digest(previous/"receipt.json") != spec["baseline_receipt"] or
                old["check"]!="joint-replay" or prev_receipt["status"]!="completed" or prev_receipt["protocol_violation"]
                or any(old[k]!=spec[k] for k in ("checks","source","task","gpu","revision","active"))
                or any(spec["models"]["coupled"][k]!=v for k,v in old["models"]["coupled"].items()
                       if k not in ("seconds","built"))
                or any(plan["files"].get(k)!=v for k,v in prev_plan["files"].items()
                       if k not in ("playgrad/planar_engine.py","scripts/gpu_worker.py","official.json","preflight.json"))):
            raise ValueError("Inconsistent reference for specialized solver")
        if job["check"] == "joint-profile":
            parent = ledger/expected.replace("joint-", "static-")
            reference = json.loads((parent/"reservation.json").read_text())["plan"]
            base = json.loads((parent/"receipt.json").read_text())
            if (spec.get("profile_parent") != parent.name or spec.get("profile_receipt") != digest(parent/"receipt.json")
                    or base["status"] != "completed" or base["protocol_violation"]
                    or reference["official"]["check"] != "joint-static"
                    or any(reference["official"][k]!=spec[k] for k in ("source","task","checks","libraries","gpu","active","revision"))
                    or any(plan["files"].get(k)!=v for k,v in reference["files"].items()
                           if k not in ("official.json","preflight.json","scripts/gpu_worker.py"))):
                raise ValueError("Changed profile source")
        stock = old["models"]["stock"]
    else:
        stock = spec["models"]["stock"]
    if (prior["check"] != "bench-transfer" or prior["gpu"] != job["gpu"] or prior["task"] != job["task"]
            or original["official"]["revision"] != spec["revision"] or receipt["status"] != "completed"
            or receipt["protocol_violation"] or {stock["library"]:stock["sha256"]} != json.loads((folder/"cache.json").read_text())
            or plan["files"]["actors/policy_spec.json"] != receipt["hashes"]["bench/policy_spec.json"]):
        raise ValueError("Invalid joint replay source")
    for row in spec["checks"]:
        actor = f"actor_{row['update']:06d}.npz"
        if (not row["actor"] == receipt["hashes"]["bench/ckpt/"+actor] == plan["files"]["actors/"+actor]
                or row["trace_sha256"] != plan["files"][f"reference/{row['update']:06d}.npz"]):
            raise ValueError("Invalid joint actor or reference")


def check_frozen_source(ledger, plan):
    """Only inference of an existing timed-out Kinetix run, on all saved EMAs."""
    spec = plan["official"]
    task = spec["task"]
    name = dict(zip(TASKS["frozen-family"], ("transfer-walker-001","transfer-halfcheetah-001")))[task]
    if spec["source"] != name or not spec["partial"] or spec["check"] != "frozen-family":
        raise ValueError("Invalid evaluation source")
    src = ledger/name
    original = json.loads((src/"reservation.json").read_text())["plan"]
    parent, = original["jobs"]
    receipt = json.loads((src/"receipt.json").read_text())
    if (parent["check"] != "bench-transfer" or parent["task"] != task or
            any(spec[k] != original["official"][k] for k in ("library","sha256","revision")) or
            digest(src/"receipt.json") != spec["receipt"] or receipt["status"] != "timed_out" or
            receipt["protocol_violation"] or "bench/DONE" in receipt["hashes"]):
        raise ValueError("Expected timed-out stock training receipt")
    actors = sorted(path for path in receipt["hashes"] if re.fullmatch(r"bench/ckpt/actor_\d{6}\.npz",path))
    rows = [int(Path(path).stem.split("_")[-1]) for path in actors]
    if not (2 <= len(rows) <= 21 and rows == list(range(0,24414,1220))[:len(rows)]
            and rows == spec["updates"] and rows[-1] == spec["last_saved"]):
        raise ValueError("Unexpected frozen evaluation cadence")
    expected = {"actors/"+path[6:]:receipt["hashes"][path]
                for path in [*actors, "bench/eval_bench_nominal.json", "bench/policy_spec.json"]}
    if {p:h for p,h in plan["files"].items() if p.startswith("actors/")} != expected:
        raise ValueError("Changed deployment inputs")


def check_ppo_source(ledger, plan):
    """Bind a score-only request to a completed, distinct training receipt."""
    spec = plan["official"]
    name = spec["source_run"]
    if not re.fullmatch(r"kinetix-ppo-(?:first|prefix)-\d{3}", name):
        raise ValueError("Unknown PPO source")
    source = ledger/name
    path = source/"receipt.json"
    receipt = json.loads(path.read_text())
    prior = json.loads((source/"reservation.json").read_text())["plan"]
    hashes = receipt["hashes"]
    actors = {f"model-{row['update']}.msgpack":row["sha256"] for row in spec["actors"]}
    if (not actors or len(actors) != len(spec["actors"]) or spec["updates"] != 0
            or prior["jobs"][0]["check"] != name.rsplit("-",1)[0]
            or receipt["status"] != "completed" or receipt.get("protocol_violation")
            or spec["training_receipt_sha256"] != digest(path)
            or spec["training_settings_sha256"] != hashes["effective.json"]
            or spec["training_update_sha256"] != hashes["update.json"]
            or any(prior["official"][k]!=spec[k] for k in ("library","sha256","task"))
            or actors != {k:v for k,v in hashes.items() if k.endswith(".msgpack")}
            or any(plan["files"].get(k) != v for k,v in actors.items())):
        raise ValueError("Invalid frozen PPO actors")


def reserve(ledger, run_id, plan, allowance, *, posted=None):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,60}", run_id):
        raise ValueError("Bad run ID")
    if not math.isfinite(allowance) or not RESERVE <= allowance <= MAX_USD:
        raise ValueError("Supply a total authorization between $1 and $30")
    # The caller holds the cross-process ledger lock until the reservation is durable.
    active = 0
    total = RESERVE
    job = plan.get("jobs",[{}])[0]
    if job.get("check") == "kinetix-ppo-score":
        check_ppo_source(ledger, plan)
    if job.get("check") == "frozen-family":
        check_frozen_source(ledger, plan)
    if job.get("check") in JOINT_CHECKS:
        check_joint_source(ledger, plan)
    if job.get("check") == "boundary-control":
        check_boundary_control(ledger, plan)
    if job.get("check") == "family-tape":
        check_tape_sources(ledger, plan)
    if job.get("check") == "sensor-replay":
        check_sensor_source(ledger, plan)
    if job.get("check") == "sensor-layers":
        check_layer_sources(ledger, plan)
    for path in ledger.glob("*/reservation.json"):
        prior = json.loads(path.read_text())
        receipt = path.parent/"receipt.json"
        earlier = prior["plan"].get("jobs",[{}])[0]
        physics = job.get("check") in PHYSICS and earlier.get("check") in PHYSICS
        windows = job.get("check") == earlier.get("check") == "family-windows"
        if physics or windows:
            current = set(job.get("levels", ()))
            previous = set(earlier.get("levels", ()))
            if not current or not previous:
                raise RuntimeError("Missing physics probe identities")
            overlap = current & previous
            if overlap:
                record = json.loads(receipt.read_text()) if receipt.is_file() else None
                allowed = (physics and job["check"] == "family-tape" and earlier["check"] == "family-probe"
                           and all(path.parent.name == TAPE_SOURCES[name] for name in overlap))
                if (not record or (record.get("status") == "completed" and not allowed)
                        or any(f"levels/{name}/decisions.npz" in record.get("hashes", {}) for name in overlap)):
                    raise RuntimeError("Duplicate physics probe or tape: " + str(sorted(overlap)))
        if job.get("check") in BENCH and job.get("check")==earlier.get("check") and job.get("task")==earlier.get("task"):
            different_actors = (job["check"] == "kinetix-ppo-score" and
                                plan["official"]["source_run"] != prior["plan"]["official"]["source_run"])
            if not receipt.is_file() or (not different_actors and json.loads(receipt.read_text()).get("status")=="completed"):
                raise RuntimeError("Duplicate official benchmark")
        if job.get("check") in DENSE and job==earlier and plan.get("bundle_sha256")==prior["plan"].get("bundle_sha256"):
            if not receipt.is_file() or json.loads(receipt.read_text()).get("status")=="completed":
                raise RuntimeError("Duplicate training trial")
        if not receipt.is_file():
            # Different simulators, input bundles and output paths. Both use the
            # same locked reservation, duplicate, budget and deadline checks.
            independent = ({job.get("check"), earlier.get("check")} <= {"bench-official", "bench-transfer", *KINETIX_PPO, "frozen-family", "hopper-replay"}
                           and all(x.get("task") in TASKS[x["check"]] for x in (job, earlier))
                           and (path.parent/"call.json").is_file())
            if (not (independent or windows or physics or (job.get("check") in DENSE and earlier.get("check") in DENSE) or
                     job.get("check") == earlier.get("check") and job.get("check") in BENCH)
                    or time.time()-prior["time"]>900):
                raise RuntimeError("Unresolved previous submission: "+path.parent.name)
            active+=1
            total+=RESERVE
            continue
        if json.loads(receipt.read_text()).get("protocol_violation"):
            raise RuntimeError("Unresolved deadline violation")
        rows = (posted or {}).get(path.parent.name,[])
        if rows:
            costs=[float(r["cost_usd"]) for r in rows]
            if not all(math.isfinite(x) and x>=0 for x in costs):
                raise ValueError("Invalid billing data")
            total+=sum(costs)+.05
        else:
            total+=RESERVE
    if active>=MAX_CONCURRENT:
        raise RuntimeError("All parallel slots reserved")
    if total > allowance:
        raise RuntimeError("Batch allowance exhausted")
    run = ledger/run_id
    run.mkdir()
    write(run/"reservation.json", dict(plan=plan, reserved_usd=RESERVE, committed_upper_usd=total, concurrent=active+1, allowance=allowance, time=time.time()))
    return run


def collect(run, result, *, recover=False):
    files, meta = result
    if sum(map(len, files.values())) > MAX_RESULT:
        raise ValueError("Output size exceeds limit")
    reservation = run/"reservation.json"
    job = (json.loads(reservation.read_text())["plan"].get("jobs",[{}])[0]
           if reservation.is_file() else {})
    gpu = job.get("gpu","L4")
    compressed = {"coupled/device.json.gz", "coupled/window.hlo.gz"} if job.get("check") == "joint-profile" else set()
    if job.get("check") == "kinetix-ppo-first":
        compressed = {"model-0.msgpack", "model-1.msgpack"}
    elif job.get("check") in ("kinetix-ppo-prefix", "kinetix-jax2d-prefix"):
        compressed = {f"model-{n}.msgpack" for n in (0, 1, *range(64, 763, 64), 762)}
    protected = {"reservation.json", "receipt.json", "app.json", "call.json", "launcher.json", "cache.json"}
    if (run/"receipt.json").exists():
        raise FileExistsError("Already collected")
    pending = []
    for name, data in files.items():
        dst = run/name
        if (not dst.resolve().is_relative_to(run.resolve()) or Path(name).is_absolute() or
            ".." in Path(name).parts or str(Path(name)) != name or name in protected or
            dst.resolve() != run.resolve()/name or
            (name not in compressed and dst.suffix not in (".json",".jsonl",".toml",".npz",".txt",".log",".png",""))):
            raise ValueError("Unsafe output path")
        if dst.exists():
            if not recover or dst.read_bytes() != data:
                raise FileExistsError("Conflicting prior result: "+name)
        else:
            pending.append((dst,data))
    terminal = json.loads(files["terminal.json"])
    elapsed = meta["seconds"]
    for dst,data in pending:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as f:
            f.write(data)
    meta.update(status=terminal["status"], gpu=gpu, execution_estimate_usd=elapsed*RATES[gpu], billed_usd=None,
                protocol_violation=elapsed>600 or terminal["elapsed_seconds"]>575,
                hashes={k: digest(run/k) for k in files})
    write(run/"receipt.json",meta)
    print(terminal, "Function seconds", elapsed, flush=True)
    if meta["protocol_violation"] or terminal["status"] != "completed":
        raise RuntimeError("Worker did not complete cleanly. Inspect saved diagnostics.")


def cached_image(ledger, plan):
    for appfile in sorted(ledger.glob("*/app.json")):
        prior = json.loads((appfile.parent/"reservation.json").read_text())["plan"]
        inputs = ("Dockerfile.cuda","locks/sources.txt","locks/cuda-linux-x86_64.txt","scripts/sources.sh",
                  "fixtures/h4.xml","scripts/precompile.py")
        # The first control built identical units before 84a6039's inline build
        # was extracted to compile_plan. The benchmark supplies its own hashed .so.
        if (plan["jobs"][0].get("check") in BENCH and
                prior.get("files",{}).get("scripts/precompile.py") == "2396c2876a0b08d7ef258f0f2c795fa8264d6c859a4ffe1952d374e555d648cf" and
                plan["files"]["scripts/precompile.py"] == "86f4c3b3f3f8b608a951b27a6e992fbec77fe0c0f4acde5559b4ef3c9e6b7c16"):
            inputs = inputs[:-1]
        matching = (prior["bundle_sha256"] == plan["bundle_sha256"] or
                    all(k in prior.get("files",{}) and prior["files"][k] == plan["files"].get(k) for k in inputs))
        same = prior["jobs"][0]["engine"] == plan["jobs"][0]["engine"]
        if matching and (same or (plan["jobs"][0]["engine"]=="candidate" and "files" in prior)):
            return json.loads(appfile.read_text())["image"]


def dispatch(context, job, run, reuse=None):
    import modal
    if reuse:
        image = modal.Image.from_id(reuse).add_local_dir(context, "/opt/job", ignore=[] if job["engine"]=="candidate" or job["check"] in BENCH else ["cache/**"])
    else:
        image = modal.Image.from_dockerfile(context/"Dockerfile.cuda", context_dir=context,
                                            build_args={"ENGINE":job["engine"]}, ignore=[])
    app = modal.App("playgrad")
    @app.function(image=image, gpu=job["gpu"], cpu=(4,4), memory=(16384,16384), serialized=True,
                  include_source=False, timeout=590, startup_timeout=120, retries=0,
                  min_containers=0, buffer_containers=0, max_containers=1, scaledown_window=2,
                  single_use_containers=True)
    def execute(run_id, expires, check, manifest_hash, engine, libraries, seed):
        import time
        start = time.monotonic()
        import os
        import subprocess
        import signal
        from pathlib import Path
        import modal
        claims = modal.Dict.from_name("playgrad-run-claims", create_if_missing=True)
        if time.time() > expires or not claims.put(run_id, time.time(), skip_if_exists=True):
            raise RuntimeError("Expired or previously claimed run")
        if time.monotonic()-start > 60:
            raise TimeoutError("Claim took too long")
        root_job = "/opt/job" if Path("/opt/job/bundle.json").exists() else "/work"
        import hashlib
        if hashlib.sha256((Path(root_job)/"bundle.json").read_bytes()).hexdigest() != manifest_hash:
            raise RuntimeError("Worker did not receive the approved bundle")
        env = dict(os.environ, PYTHONPATH=root_job, PLAYGRAD_CHECK=check, PLAYGRAD_SEED=str(seed), PLAYGRAD_RUN_ID=run_id, PLAYGRAD_DEADLINE=str(start+600),
                   PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="0")
        if job["gpu"] == "H100":
            # Override the reused control image's Ada default before importing NablaEngine.
            env["DK_ARCH"] = "sm_90"
        if engine == "candidate" and root_job == "/opt/job":
            # Both pinned repos are already inside the control image. Load the candidate
            # directly from that source tree, as in the CPU development container.
            import shutil
            env.update(PLAYGRAD_ENGINE="candidate", PYTHONPATH=root_job+":/work/upstream/NablaEngine/src")
        if (engine == "candidate" or check in ("hopper-replay","frozen-family",*KINETIX_PPO, "boundary-control", "boundary-transfer", "bench-official", "bench-transfer", "engine-quick", "boundary-replay", *JOINT_CHECKS)) and root_job == "/opt/job":
            import shutil
            for name, expected in libraries.items():
                source = Path(root_job)/"cache"/name
                if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                    raise RuntimeError("Invalid precompiled library")
                shutil.copyfile(source, Path(env["DK_CACHE_DIR"])/name)
        # Resolve the complete set from the hash-locked JAX CUDA wheels together.
        # Retain the system driver and toolkit paths after the version-matched libraries.
        root = Path("/opt/playgrad/lib/python3.12/site-packages/nvidia")
        libs = [str(p) for p in sorted(root.glob("*/lib")) if p.is_dir()]
        env["LD_LIBRARY_PATH"] = ":".join(libs+list(filter(None,env.get("LD_LIBRARY_PATH","").split(":"))))
        for key in ("JAX_PLATFORM_NAME","JAX_PLATFORMS"):
            env.pop(key, None)
        log = Path("/tmp/worker.log")
        out = Path("/outputs")/run_id
        with log.open("w") as stream:
            p = subprocess.Popen(["/opt/playgrad/bin/python","scripts/gpu_worker.py"], env=env,
                                 cwd=root_job, stdout=stream, stderr=subprocess.STDOUT)
            def cancel(signum, frame):
                p.terminate()
            signal.signal(signal.SIGTERM, cancel)
            try:
                p.wait(timeout=550-(time.monotonic()-start))
            except BaseException:
                p.terminate()
                p.wait(timeout=10)
                raise
        files = {"worker.log":log.read_bytes()[-512000:]}
        for f in sorted(out.rglob("*")):
            if f.is_file() and not f.is_symlink() and not f.name.endswith(".tmp"):
                files[str(f.relative_to(out))] = f.read_bytes()
        return files, dict(seconds=time.monotonic()-start, returncode=p.returncode)

    with modal.enable_output(), app.run():
        write(run/"app.json",dict(app=app.app_id,image=image.object_id))
        call = execute.spawn(run.name, time.time()+300,job["check"],digest(context/"bundle.json"),job["engine"],
                             json.loads((run/"cache.json").read_text()),job.get("seed",92))
        write(run/"call.json",dict(call=call.object_id))
        result = call.get(timeout=750)
        collect(run,result)


def compiled_inputs(root, source, job):
    if job.get("check") in BENCH:
        spec = json.loads((root/"official.json").read_text())
        if job["check"] == "kinetix-jax2d-prefix":
            if ("library" in spec or "engine_version" in spec or spec["check"] != job["check"]
                    or spec["updates"] != 762 or spec["decisions"] != 762*131072
                    or spec["schedule_updates"] != 81920 or spec["seed"] != 0
                    or spec["trainer_sha256"] != digest(root/"upstream/Kinetix/experiments/ppo.py")
                    or spec["runtime_sha256"] != digest(root/"runtime.zip")):
                raise ValueError("Unverified Jax2D control")
            return []
        if job["check"] in ("sensor-replay", "sensor-layers"):
            # Only the JAX ray kernel used by the archived cameras. No physics library.
            if (spec["library"] != "libdk_rays_jax_sm_89_0ccf21ae4b19b117b5a0.so" or
                    spec["sha256"] != "ae8deb10432a0121bcadc9435bac2ccec02d5b1a5b44a8d3a9719b126d4afcb5"):
                raise ValueError("Wrong archived ray library")
        if job["check"] in ("engine-quick", "boundary-replay", *JOINT_CHECKS, "box-windows"):
            inputs = [source/name for name in spec["libraries"]]
            if (len(inputs) != (1 if job["check"] in ("box-windows",*STATIC_CHECKS) else 2) or any(p.parent != source or digest(p) != spec["libraries"][p.name]
                                        for p in inputs)):
                raise ValueError("Verification library mismatch")
            return sorted(inputs)
        path = source/spec["library"]
        if path.parent != source or spec["task"] != job["task"] or digest(path) != spec["sha256"]:
            raise ValueError("Wrong benchmark library")
        return [path]
    if job.get("levels"):
        paths = set()
        for name in job["levels"]:
            compilation = json.loads((source/name/"family.json").read_text())
            manifest = root/("runs/planar" if job.get("check")=="family-planar" else "runs/families")/name/"manifest.json"
            if (not compilation["completed"] or compilation["actual_backend"]!="nvcc" or
                compilation["manifest_sha256"] != digest(manifest)
                or compilation["level"] != name
                or compilation["model"]["library_signature"] != json.loads(manifest.read_text())["info"]["library_signature"]
                or compilation["library"]["library"] != f"libdk_g1_sm_89_{compilation['library']['key']}.so"):
                raise ValueError(f"Unverified compilation for {name}")
            path = source/compilation["library"]["library"]
            if path.parent != source or not path.is_file():
                raise ValueError("Missing local library")
            paths.add(path)
        if job.get("check") in ("family-tape", "family-windows"):
            return sorted(paths)
        rays, = source.glob("libdk_rays_jax_*.so")
        return [rays, *sorted(paths)]
    return sorted(source.glob("libdk*.so"))


def verified_inputs(root, source, job):
    paths = compiled_inputs(root, source, job)
    prefix = "libdk_g1_sm_90" if job.get("gpu") == "H100" else "libdk_(g1|rays_jax)_sm_89"
    for lib in paths:
        if lib.is_symlink() or not re.fullmatch(prefix + r"_[0-9a-f]{20}\.so",lib.name):
            raise ValueError("Unexpected cache entry")
        with lib.open("rb") as f:
            header = f.read(20)
        if header[:6] != b"\x7fELF\x02\x01" or header[18:20] != b"\x3e\x00":
            raise ValueError("Expected x86-64 ELF")
    return paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true")
    p.add_argument("--max-usd",type=float)
    p.add_argument("--id")
    p.add_argument("--recover", action="store_true")
    a = p.parse_args()
    root, ledger = Path("/bundle"), Path("/ledger")
    plan = json.loads(Path("/plan.json").read_text())
    if a.recover and (a.execute or not a.id or not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,60}",a.id)):
        p.error("Recovery requires an existing ID and cannot launch a new call")
    job = verify(root,plan,recovery=ledger/a.id if a.recover else None)
    print("Bundle verified",plan["bundle_sha256"],job, flush=True)
    if not a.execute and not a.recover:
        if job["check"] == "frozen-family":
            check_frozen_source(ledger, plan)
        if job["check"] == "family-tape":
            check_tape_sources(ledger, plan)
        if job["check"] == "sensor-replay":
            check_sensor_source(ledger, plan)
        if job["check"] == "sensor-layers":
            check_layer_sources(ledger, plan)
        if job["check"] in STATIC_CHECKS:
            check_joint_source(ledger,plan)
        if job.get("levels") or job.get("check") in BENCH:
            inputs = verified_inputs(root, Path("/prebuilt"), job)
            print("Verified offline prebuilt inputs", {p.name:digest(p) for p in inputs})
        return
    if not a.id or not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,60}",a.id):
        p.error("Supply a unique run ID")
    with (ledger/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.recover:
            import modal
            run = ledger/a.id
            call = json.loads((run/"call.json").read_text())["call"]
            return collect(run,modal.FunctionCall.from_id(call).get(timeout=60),recover=True)
        if a.max_usd is None:
            p.error("A paid call needs --max-usd")
        with tempfile.TemporaryDirectory() as tmp:
            ctx = Path(tmp)/"context"
            shutil.copytree(root,ctx)
            verify(ctx,plan)
            cache = ctx/"cache"
            cache.mkdir()
            (cache/"empty").touch()
            for lib in verified_inputs(root,Path("/prebuilt"),job):
                shutil.copyfile(lib,cache/lib.name)
            posted = Path("/posted.json")
            rows = json.loads(posted.read_text())["hourly_rows"] if posted.is_file() else {}
            run = reserve(ledger,a.id,plan,a.max_usd,posted=rows)
            write(run/"cache.json",{f.name:digest(f) for f in cache.glob("*.so")})
            try:
                reuse = cached_image(ledger,plan)
                write(run/'launcher.json',dict(sha256=digest(Path(__file__)), reused_image=reuse))
                fcntl.flock(lock, fcntl.LOCK_UN)
                dispatch(ctx,job,run,reuse)
            except BaseException:
                if not (run/"app.json").exists():
                    write(run/"receipt.json",dict(status="build_or_setup_failed", billed_usd=None))
                raise


if __name__ == "__main__":
    main()
