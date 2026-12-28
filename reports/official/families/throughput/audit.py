"""Offline receipt check. From the repo root, python reports/official/families/throughput/audit.py"""
import hashlib
import json
import re
from pathlib import Path
from statistics import median

ROOT = Path("reports")
IDS = ("transfer-walker-001", "transfer-walker-h100-001", "transfer-halfcheetah-001")


def read(file):
    return json.loads(file.read_text())


def audit(name):
    folder = ROOT / "modal" / name
    bench = folder / "bench"
    receipt = read(folder / "receipt.json")
    plan = read(folder / "reservation.json")["plan"]
    job, = plan["jobs"]
    official = plan["official"]
    assert receipt["status"] == "timed_out" and not receipt["protocol_violation"]
    for path, digest in receipt["hashes"].items():
        assert hashlib.sha256((folder/path).read_bytes()).hexdigest() == digest, path
    assert read(folder/"cache.json") == {official["library"]: official["sha256"]}
    run = read(bench / "run.jsonl")
    physics = run["task"]["physics"]
    assert physics["version"] == "1.0.5" and not physics["built"]
    assert official["library"].endswith(physics["key"]+".so")
    config = read(bench / "config.json")["values"]
    stride, budget = config["run.log_every"], config["run.updates"]
    batch = config["learner.num_envs"] * config["learner.window.horizon"]
    logs = list(map(json.loads, (bench/"log.jsonl").read_text().splitlines()))
    for index, row in enumerate(logs):
        assert row["update"] == stride*index and row["env_steps"] == (1+stride*index)*batch
    last = logs[-1]
    partial = read(ROOT / "official/results" / name / "partial.json")
    saved = [int(p.stem[6:]) for p in sorted((bench/"ckpt").glob("actor_*.npz"))]
    assert saved == list(range(0, partial["last_saved_update"]+1, config["run.ckpt_every"]))
    assert saved[-1]*batch == partial["last_saved_steps"] and len(saved) == partial["light_checkpoints"]
    full, = (bench/"ckpt").glob("full_*.npz")
    nominal = read(bench/"eval_bench_nominal.json")["results"]
    assert sorted(map(int, nominal)) == saved[1:]
    # The log row at u follows the checkpoint(s) saved just before update u.
    ordinary = [(b["wall_s"]-a["wall_s"])/stride for a,b in zip(logs, logs[1:])
                if b["update"] % config["run.ckpt_every"] and b["update"] % config["run.full_ckpt_every"]]
    assert config["run.ckpt_every"] % stride == config["run.full_ckpt_every"] % stride == 0
    pace = (last["wall_s"]-logs[0]["wall_s"])/last["update"]
    remaining = budget - last["update"] - 1
    projected = receipt["seconds"] + pace*remaining
    return dict(id=name, gpu_request=job["gpu"], gpu_actual=run["gpu"], library=official["library"],
                budget=budget, work_cutoff=job["work_cutoff"], logged_rows=len(logs),
                zero_based_index=last["update"], confirmed_updates=last["update"]+1,
                decisions=last["env_steps"], last_full=int(full.stem[5:]), last_ema=saved[-1],
                trainer_seconds=last["wall_s"], receipt_seconds=receipt["seconds"],
                estimated_usd=receipt["execution_estimate_usd"],
                pre_loop_compile_seconds=int(re.search(r"compiled the update in (\d+) s", (folder/"worker.log").read_text())[1]),
                first_logged_wall_s=logs[0]["wall_s"], eval_seconds_rounded_sum=round(sum(r["seconds"] for r in nominal.values()),1),
                ms_per_update_after_initial=pace*1000, median_noncheckpoint_ms=1000*median(ordinary),
                median_noncheckpoint_budget_seconds=budget*median(ordinary),
                projected_seconds=projected, throughput_increase_pct=100*(pace*budget/(job["work_cutoff"]-(projected-pace*budget))-1))


if __name__ == "__main__":
    assert len({(ROOT/"modal"/name/"bench/config.json").read_bytes() for name in IDS[:2]}) == 1
    print(json.dumps([audit(name) for name in IDS], indent=2))
