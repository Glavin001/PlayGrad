"""Local packaging only. The separate serial launcher requires an explicit spend allowance."""
import shutil
from pathlib import Path

from .files import read, sha, write
from .report import revision, tree_hash
from .supervisor import budget

FILES = (
    "Dockerfile.cuda", "locks/cuda-linux-x86_64.txt", "locks/sources.txt", "configs/small.toml", "configs/ppo.toml", "configs/shac.toml", "scripts/sources.sh",
    "scripts/native_trial.py", "scripts/bench_eval.py", "scripts/families_gpu.py", "scripts/edge_gpu.py", "scripts/gpu_smoke.py", "scripts/closed_eval.py", "scripts/precompile.py", "scripts/gpu_worker.py", "notices/Kinetix.txt", "notices/Player-1.txt",
    *("reports/modal/h4-control-003/task/"+x for x in ("config.json","policy_spec.json",
        "ckpt/actor_000000.npz","ckpt/actor_000001.npz","ckpt/full_000001.npz")),
    *("reports/modal/h4-control-002/control/"+x for x in ("config.resolved.toml","policy_spec.json",
        "ckpt/actor_000000.npz", "ckpt/actor_000032.npz", "ckpt/full_000032.npz")),
    *("fixtures/"+x for x in ("h4.xml", "h4-scene.json", "h4-reset.json", "variants.json", "probes.json",
                              "thrust.json", "player.json")),
    *("playgrad/"+x+".py" for x in ("__init__", "files", "families", "edge", "physics", "levels", "overlaps", "engine", "evaluate", "nabla", "aim", "craft", "player_clock",
                                     "inference", "ppo", "shac", "probes", "gpu_task", "supervisor", "train")),
)


def manifest(levels=(), family_training=False, ppo_replay=False, family_windows=False, critic_replay=False, critic_precision=False, dense=False, planar=False, family_tape=False):
    files = list(FILES)
    if family_tape:
        from scripts.modal_run import validate_tape_levels
        validate_tape_levels(levels)
        if any((family_training, family_windows, ppo_replay, critic_replay, critic_precision, dense, planar)):
            raise ValueError("Tape capture requires an isolated bundle")
    if planar:
        if (not 1 <= len(levels) <= 3 or
                any((family_training, family_windows, dense, critic_precision, critic_replay, ppo_replay))):
            raise ValueError("Use an isolated one to three model planar probe")
        files.extend(["playgrad/planar.py", "playgrad/planar_kernels.py", "playgrad/planar_engine.py",
                      "notices/Jax2D.txt", "scripts/planar_probe.py"])
    if dense:
        if family_windows or ppo_replay or critic_replay or critic_precision or bool(levels)!=family_training:
            raise ValueError("Use an isolated dense learning bundle")
        files.extend(["scripts/critic_replay.py","scripts/dense_checkpoint.py",
                      "scripts/family_dense.py" if family_training else "scripts/dense_trial.py"])
        if family_training:
            files.append("scripts/family_ppo.py")
    if critic_precision:
        if levels or family_training or family_windows or ppo_replay or critic_replay:
            raise ValueError("Frozen precision probes require an isolated bundle")
        root = Path("reports/modal/critic-replay-001")
        receipt = root/"receipt.json"
        if sha(receipt)!="238e524036cbd8f5220a381e30dbe4b1899b57b10de549867da869f4ab9f1b20":
            raise ValueError("Unrecognized source run")
        hashes = read(receipt)["hashes"]
        updates = read(root/"task/gradients.json")["direction_updates"]
        sources = ["task/"+p for p in ("config.json","config.resolved.toml","policy_spec.json",
                                        "gradients.json","windows.npz","log.jsonl")]
        sources += [f"directions/direction_{u:06d}.npz" for u in updates]
        sources += [f"task/ckpt/full_{u:06d}.npz" for u in sorted(set(updates)|set(range(128,145)))]
        for name in sources:
            if sha(root/name)!=hashes[name]:
                raise ValueError(f"Unverified precision input {name}")
            files.append(str(root/name))
        files.extend(["scripts/critic_direction.py","scripts/critic_batch.py"])
    if critic_replay:
        if levels or family_training or family_windows or ppo_replay:
            raise ValueError("Critic replay uses only the native h4 task")
        files.extend(["scripts/critic_replay.py", "scripts/critic_direction.py"])
    if family_windows:
        if not 1<=len(levels)<=4 or family_training or ppo_replay:
            raise ValueError("Window diagnostics require one to four isolated models")
        files.extend(["playgrad/windows.py","scripts/windows.py"])
    if ppo_replay:
        if levels or family_training:
            raise ValueError("The exported Kinetix actor is for a single h4 evaluation")
        from scripts.ppo_device_deps import WHEEL, DIGEST
        folder = Path("runs/ppo-device")
        record = read("reports/ppo-device.json")["playgrad"]
        if (sha(folder/"actor.json") != record["package"] or
                sha(folder/"actor.jax") != record["policy"]["sha256"] or
                sha(folder/"reference.npz") != record["policy"]["reference"] or
                sha("reports/original-ppo/model-32.msgpack") != record["policy"]["checkpoint"]):
            raise ValueError("Only the CPU-verified original Kinetix actor may be replayed")
        if sha(folder/WHEEL) != DIGEST:
            raise ValueError("Unexpected dependency")
        files.extend(["scripts/ppo_device.py","scripts/ppo_device_deps.py","playgrad/ppo_replay.py"])
        files.extend(str(folder/name) for name in ("actor.jax","actor.json","reference.npz",WHEEL))
    if levels:
        files.extend(["playgrad/device_trace.py","playgrad/kinetix_tape.py"])
        inventory = read("reports/families.json")["levels"]
        if len(levels) > 8 or len(set(levels)) != len(levels) or not set(levels) <= set(inventory):
            raise ValueError("Expected one to eight unique known levels")
        for name in levels:
            package = Path("runs/families")/name
            if sha(package/"manifest.json") != inventory[name]["manifest_sha256"]:
                raise ValueError("Unverified family package")
            if planar:
                proof = f"reports/planar/diagnostic/{name}/probe.json"
                planar_model = f"runs/planar/{name}/manifest.json"
                record, model = read(proof), read(planar_model)
                if (model["original"] != sha(package/"manifest.json")
                        or record["signature"] != model["info"]["library_signature"]
                        or record["backend"] != "cpu_free_step_numerical_diagnostic"
                        or not record["motion"]["permutation"] or record["motion"]["event_misses"]
                        or record["derivative"]["disconnected_peak"] > 1e-6
                        or max(record["motion"]["peak"].values()) >= 1e-4
                        or not record["derivative"]["rows"]
                        or any(not (row["same_pairs"] and row["same_event"] and
                                    row["absolute_error"] < .01*abs(row["reverse"]))
                               for row in record["derivative"]["rows"])):
                    raise ValueError("Unverified planar model")
                files.extend([proof, planar_model])
            if family_windows:
                evidence=f"reports/windows/{name}/windows.json"
                reference=read(evidence)
                from scripts.window_inventory import verify
                verify(reference, name, inventory[name])
                if sha(evidence) != read("reports/windows/inventory.json")["files"].get(name):
                    raise ValueError("Unverified local finite differences")
                files.append(evidence)
            for part in ("manifest.json","reference.json","model.xml","case.json"):
                files.append(str(package/part))
    if family_training:
        if len(levels) != 1:
            raise ValueError("Training requires exactly one level")
        files.extend(["scripts/family_train.py","playgrad/family_task.py"])
    extra = {k:True for k,v in (("family_tape",family_tape),("planar",planar),("dense",dense),("critic_precision",critic_precision),("critic_replay",critic_replay),("ppo_replay",ppo_replay),("family_windows",family_windows)) if v}
    return dict(**extra,base_revision=revision(), source_sha256=tree_hash(), levels=list(levels),
                family_training=family_training, files={p:sha(p) for p in files})


def bundle(out, levels=(), family_training=False, ppo_replay=False, family_windows=False, critic_replay=False, critic_precision=False, dense=False, planar=False, family_tape=False):
    if dense:
        evidence = read("runs/dense-preflight.json")
        if evidence["source_sha256"] != tree_hash() or evidence["revision"]!=revision() or not evidence["passed"]:
            raise ValueError("Re-run the dense training preflight")
    elif read("reports/phase1.json")["source_sha256"] != tree_hash():
        raise ValueError("Run local verification on the current tree first")
    out.mkdir(parents=True, exist_ok=False)
    data = manifest(levels, family_training, ppo_replay, family_windows, critic_replay, critic_precision, dense, planar, family_tape)
    for name in data["files"]:
        dst = out/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if Path(name).is_symlink():
            raise ValueError(name)
        shutil.copyfile(name, dst)
    write(out/"bundle.json", data)
    print(out/"bundle.json")


def validate(root):
    requested = read(root/"bundle.json")
    expected = manifest(requested["levels"], requested["family_training"], requested.get("ppo_replay",False),
                        requested.get("family_windows",False), requested.get("critic_replay",False),
                        requested.get("critic_precision",False), requested.get("dense",False), requested.get("planar",False),
                        requested.get("family_tape",False))
    if read(root/"bundle.json") != expected:
        raise ValueError("Manifest differs from current checkout")
    files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() or p.is_symlink()}
    if files != {*expected["files"], "bundle.json"}:
        raise ValueError("Unexpected bundle contents")
    for name, digest in expected["files"].items():
        if (root/name).is_symlink() or sha(root/name) != digest:
            raise ValueError(f"Changed bundle file {name}")
    return expected


def plan(args):
    seconds = args.max_run_seconds
    work = budget(seconds, args.max_gpu_seconds)
    if args.max_gpu_seconds > 600 or seconds != 600:
        raise ValueError("The integration worker uses a fixed 600-second envelope")
    if args.check not in ("integration-smoke","control-score") and getattr(args, "engine", "control") != "candidate":
        raise ValueError("Matched training requires the validated candidate")
    m = validate(args.bundle)
    if args.check.startswith("family-") != bool(m["levels"]) or (args.check in ("family-train","family-dense-shac","family-dense-nablapo","family-dense-ppo")) != m["family_training"]:
        raise ValueError("Check and staged levels disagree")
    if (args.check=="family-tape") != m.get("family_tape",False):
        raise ValueError("Stage --family-tape only for trace capture")
    if (args.check=="family-planar") != m.get("planar",False):
        raise ValueError("Use --planar only for planar probes")
    if (args.check=="family-windows") != m.get("family_windows",False):
        raise ValueError("Stage --family-windows only for the gradient window check")
    if (args.check=="critic-precision") != m.get("critic_precision",False):
        raise ValueError("Stage --critic-precision only for the frozen precision check")
    if (args.check in ("critic-replay","critic-lr")) != m.get("critic_replay",False):
        raise ValueError("Stage --critic-replay only for native critic training checks")
    if (args.check=="ppo-replay") != m.get("ppo_replay",False):
        raise ValueError("Stage --ppo-replay only for the PPO replay check")
    if ("dense-" in args.check)!=m.get("dense",False):
        raise ValueError("Dense check and staged bundle disagree")
    job = dict(check=args.check, levels=m["levels"], gpu=args.gpu, max_calls=1, max_gpu_seconds=args.max_gpu_seconds,
               work_cutoff=work, publication_cutoff=575, timeout=590, startup_timeout=120,
               retries=0, engine=getattr(args, "engine", "control"), cpu=4, memory_mib=16384,
               projected_usd=0.1764, reservation_usd=1.0, billable_gpu_estimate_usd=round(seconds*.000206, 6))
    if m.get("dense"):
        job["seed"] = args.seed
    write(args.out, dict(provider=args.backend, dry_run=True, jobs=[job], **m,
                         bundle_sha256=sha(args.bundle/"bundle.json"),
                         estimate_basis="L4 + 4 cores + 16 GiB for 600 s. Reserve $1 per launch including build and startup."))
    print(args.out)
