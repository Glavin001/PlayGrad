"""Compare two independent feedback rollouts of each frozen release EMA."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from playgrad.files import read, sha, write
from scripts.family_feedback import select
from scripts.modal_run import RATES
from scripts.official_nabla import require
from scripts.transfer_drift import applied, rows


def outcomes(curve):
    trained = curve[1:]
    require(trained and curve[0]["update"] == 0, "include the untrained actor")
    def category(row):
        a, b = (row[k] == "goal" for k in ("engine", "original"))
        return ("both" if b else "lost") if a else ("gained" if b else "neither")
    groups = Counter(category(r) for r in trained)
    first = next((r for r in trained if category(r) == "both"), None)
    sustained = None
    for r in reversed(trained):
        if category(r) != "both":
            break
        sustained = r
    return dict(n=len(trained), paired={k:groups[k] for k in ("both", "lost", "gained", "neither")},
                win_gap=(groups["gained"]-groups["lost"])/len(trained),
                mean_score_gap=float(np.mean([r["gap"] for r in trained])),
                first_joint_goal=first, first_joint_goal_through_final=sustained)


def report(job):
    from playgrad.families import inputs
    from playgrad.levels import Level
    from scripts.boundary_replay import UPDATES
    task, bench, out, chosen = rows(job)
    active = inputs(Level(task))[0]
    root = bench.parent
    receipt = read(root/"receipt.json")
    spec = read(root/"reservation.json")["plan"]["official"]
    from scripts.family_archive import sources
    feedback_root, feedback_receipt = sources(root)
    partial = feedback_root != root
    require(spec.get("frozen_feedback") and task == spec["task"], "expected native feedback")
    def verified(filename):
        base, evidence = (feedback_root, feedback_receipt) if filename.startswith("feedback/") else (root, receipt)
        path = base/filename
        require(sha(path) == evidence["hashes"][filename], "changed " + filename)
        return path
    native = read(verified("feedback/result.json"))
    nominal = read(verified("bench/eval_bench_nominal.json"))
    updates = UPDATES[:len(chosen)]
    require(partial == (updates != UPDATES), "inconsistent run completion")
    rule = select(nominal, updates, partial=partial)
    if partial:
        require(rule == read(out/"selection.json") and native["source"] == job, "partial selection drift")
        require(native["runtime"]["key"] in spec["library"], "different replay model")
        config = read(verified("bench/config.json"))
        training = {"seed": config["values"]["run.seed"], "engine": native["runtime"]}
    else:
        training = read(verified("evaluation.json"))
    require(native["task"] == task and native["policy"] == sha(verified("bench/policy_spec.json"))
            and training["engine"]["key"] == native["runtime"]["key"]
            and native["selection"] == read(verified("feedback/selection.json")) == rule,
            "training and deployment mismatch")
    curve = []
    for u, ref, engine in zip(updates, chosen, native["rows"], strict=True):
        path = verified(f"feedback/{u:06d}.npz")
        require(engine["actor"] == ref["actor_sha256"] == sha(verified(f"bench/ckpt/actor_{u:06d}.npz"))
                and u == ref["update"] == engine["update"] and sha(path) == engine["trace"], "unpaired actor")
        with np.load(path) as a, np.load(out/f"{u:06d}/native.npz") as b:
            n = min(ref["steps"], engine["steps"])
            require(len(a["actions"]) == engine["steps"] and n > 0 and
                    float(a["scores"][-1]) == engine["score"] and not a["events"][:-1].any() and
                    {1:"goal",0:"timeout",-1:"hazard"}[int(a["events"][-1])] == engine["event"],
                    "wrong terminal record")
            actions = [applied(x["actions"], active) for x in (a,b)]
            seconds = nominal["results"].get(str(u), {}).get("wall_s", 0.)
            curve.append(dict(update=u, actor=engine["actor"], decisions=ref["decisions"],
                wall_s=seconds, training_estimate_usd=seconds*RATES[receipt["gpu"]],
                nominal=ref["nominal_return"], engine=engine["event"], original=ref["outcome"],
                engine_steps=engine["steps"], original_steps=ref["steps"], engine_score=engine["score"],
                original_score=ref["score"], gap=ref["score"]-engine["score"],
                engine_effort=float(np.square(actions[0]).sum()), original_effort=float(np.square(actions[1]).sum()),
                initial_observation_delta=float(np.max(abs(a["observations"][0]-b["observations"][0]))),
                initial_action_delta=float(np.max(abs(a["actions"][0]-b["actions"][0]))),
                common_steps=n, max_active_command_delta=float(np.max(abs(actions[0][:n]-actions[1][:n])))))
    result = dict(task=task, seed=training["seed"], gpu=receipt["gpu"], selection=rule,
        definition="Original minus stock NablaEngine. One authored start and seed. Counts exclude initialization. Adjacent checkpoints are correlated. Effort sums squared bound commands. Time is trainer wall clock at evaluation. Cost excludes startup and postflight.",
        function_s=receipt["seconds"], function_estimate_usd=receipt["execution_estimate_usd"],
        peak=next(row for row in curve if row["update"] == rule["peak"]), final=None if partial else curve[-1],
        **outcomes(curve), curve=curve)
    if partial:
        result.update(last_saved=curve[-1], first_joint_goal_through_final=None,
                      replay_s=feedback_receipt["seconds"], replay_gpu=feedback_receipt["gpu"],
                      replay_estimate_usd=feedback_receipt["execution_estimate_usd"])
    write(out/"transfer-gap.json", result)
    print(task, result["paired"], "selected", rule["peak"], result["peak"]["original"],
          "last saved", curve[-1]["original"])
    return result


if __name__ == "__main__":
    report(sys.argv[1])
