"""Reconcile each original Kinetix trajectory with the exact actor and nominal result."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from playgrad.files import read, sha, write
from scripts.official_nabla import require
from scripts.transfer_run import verify_transfer


def report(name, root=Path("reports")):
    run = root/"modal"/name/"bench"
    out = root/"official/results"/name
    original = read(out/"native-curve.json")
    task = original["level"]
    full = (run/"DONE").is_file()
    free_disk = full and read(run.parent/"reservation.json")["plan"]["jobs"][0]["check"] == "boundary-transfer"
    audit = verify_transfer(task, run, free_disk=free_disk) if full else read(out/"partial.json")
    require(audit["task"] == task, "wrong original task")
    require(original["policy"] == sha(run/"policy_spec.json")
            and original["inference"] == sha("upstream/NablaPO/src/nablapo/policy/load.py"),
            "changed policy or inference implementation")
    nominal = read(run/"eval_bench_nominal.json")["results"] if (run/"eval_bench_nominal.json").exists() else {}
    actors = sorted((run/"ckpt").glob("actor_*.npz"))
    matches = []
    for row, actor in zip(original["rows"], actors, strict=True):
        update = int(actor.stem.split("_")[1])
        tape = out/f"{update:06d}"/"native.npz"
        require(row["level"] == task and row["update"] == update and sha(tape) == row["trajectory"]
                and sha(actor) == row["actor"] and row["source"] == sha("reference/official_bridge_policy.py"),
                "inconsistent trajectory")
        with np.load(tape, allow_pickle=False) as data:
            require(all(np.isfinite(data[k]).all() and len(data[k]) == row["steps"] for k in data.files)
                    and data["actions"].shape == (row["steps"],6), "bad replay")
            np.testing.assert_allclose(data["rewards"].sum(), row["score"], rtol=0, atol=5e-6)
            action_energy = float(np.square(data["actions"]).sum())
        with np.load(actor, allow_pickle=False) as ckpt:
            from nablapo.core.checkpoint import read_meta
            meta = read_meta(actor)
            require(meta["actor"] == "ema" and meta["update"] == update and
                    all(np.isfinite(ckpt[k]).all() for k in ckpt.files if ckpt[k].dtype.kind == "f"),
                    "expected a finite EMA actor")
        value = nominal.get(str(update),{}).get("return")
        matches.append(dict(update=update, decisions=meta["env_steps"], nominal_return=value,
                            score=row["score"], outcome=row["event"], steps=row["steps"],
                            squared_command_sum=action_energy, actor_sha256=sha(actor)))
    require(matches[0]["update"] == 0, "missing initialization")
    if full:
        require(audit["actor_sha256"] == matches[-1]["actor_sha256"], "wrong final actor")
    wins = [x for x in matches if x["outcome"]=="goal"]
    result = dict(task=task, complete=full, first_goal=wins[0] if wins else None, initial=matches[0],
                  final=matches[-1] if full else None, best_observed=max(matches,key=lambda x:x["score"]),
                  outcomes=dict(Counter(x["outcome"] for x in matches)), checkpoints=matches,
                  scope="One deterministic authored start per checkpoint. Best is retrospective. No held-out claim.",
                  effort="Squared sum across all six clipped commands, including unbound channels. Not energy.")
    if free_disk:
        result["contact_xml"] = audit["contact_xml"]
    write(out/"comparison.json", result)
    print(json.dumps({k:v for k,v in result.items() if k!="checkpoints"}, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    report(p.parse_args().id)
