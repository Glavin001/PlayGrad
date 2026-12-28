"""Archive a bounded result, validating returned file hashes before reading any checkpoint."""
import argparse
from pathlib import Path
import shutil

from playgrad.files import read, sha, write
from scripts.official_nabla import export_actor, require, verify_run


def receive(run, ledger=Path("runs/modal-ledger"), reports=Path("reports/modal")):
    require(Path(run).name == run and run not in ("", ".", ".."), "invalid run")
    source, target = ledger/run, reports/run
    receipt = read(source/"receipt.json")
    plan = read(source/"reservation.json")["plan"]
    job, = plan["jobs"]
    check = job["check"]
    require(check in ("bench-official","bench-transfer","boundary-transfer","boundary-control") and job["engine"] == "control", "unrelated job")
    require(read(source/"launcher.json")["sha256"] == plan["official"]["launcher"], "unverified launcher")
    require(read(source/"cache.json") == {plan["official"]["library"]:plan["official"]["sha256"]},
            "different precompiled library")
    for name, expected in receipt.get("hashes", {}).items():
        file = source/name
        require(file.resolve().is_relative_to(source.resolve()) and not file.is_symlink()
                and sha(file) == expected, f"invalid receipt for {name}")
    if not target.exists():
        shutil.copytree(source, target)
    require({str(p.relative_to(source)):sha(p) for p in source.rglob("*") if p.is_file()} ==
            {str(p.relative_to(target)):sha(p) for p in target.rglob("*") if p.is_file()}, "archive mismatch")
    require(not receipt.get("protocol_violation"), "time limit violation")
    task = job["task"]
    if check in ("bench-transfer", "boundary-transfer", "boundary-control"):
        from scripts.transfer_run import verify_transfer
        from functools import partial
        verify = partial(verify_transfer,free_disk=check == "boundary-transfer")
    else:
        verify = verify_run
    run_dir = target/"bench"
    if (check in ("bench-transfer", "boundary-transfer", "boundary-control") and receipt["status"] == "timed_out"
            and not (run_dir/"DONE").exists()):
        from nablapo.core import checkpoint
        from playgrad.transfer import resolved_transfer
        import json
        cfg, _ = resolved_transfer(task,free_disk=check == "boundary-transfer")
        require(read(run_dir/"config.json")["values"] == json.loads(json.dumps(cfg.values)),
                "unverified partial config")
        actors = sorted((run_dir/"ckpt").glob("actor_*.npz"))
        require(len(actors) > 1, "no updated actor to score")
        for i, path in enumerate(actors):
            meta = checkpoint.read_meta(path)
            require(meta["actor"] == "ema" and meta["update"] == i*cfg.config.run.ckpt_every,
                    "incomplete partial checkpoint sequence")
        result = dict(task=task, status="timed_out", complete=False, last_saved_update=meta["update"],
                      last_saved_steps=meta["env_steps"], light_checkpoints=len(actors))
        write(Path("reports/official/results")/run/"partial.json", result)
        return result
    if not (run_dir/"DONE").exists():
        raise RuntimeError(f"Incomplete {run}. Preserved the partial result for inspection.")
    result = verify(task, run_dir)
    if check == "boundary-transfer":
        require(result["contact_xml"] == plan["official"]["contact_xml"] and
                f'libdk_g1_sm_89_{result["engine"]["key"]}.so' == plan["official"]["library"], "wrong boundary physics")
    if receipt["status"] == "completed":
        require(result == read(target/"evaluation.json"), "host and device verification disagree")
    else:
        result["worker_failure"] = read(target/"terminal.json")
    out = Path("reports/official/results")/run
    write(out/"verified.json", result)
    if check == "bench-official" and not (out/"policy").exists():
        export_actor(task, run_dir, out/"policy")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    print(receive(parser.parse_args().run))
