"""Audit h4 native training logs and compare an instrumented replay without checkpoint metadata."""
import argparse
import json
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from playgrad.inference import load

BASE = Path("reports/modal/native-nablapo-001/task")


def compare(a,b):
    with np.load(a) as x, np.load(b) as y:
        if set(x.files) != set(y.files):
            raise ValueError("Mismatched checkpoint trees")
        delta = {}
        for name in x.files:
            if name == "__meta__":
                continue
            u, v = x[name], y[name]
            if u.shape != v.shape or u.dtype != v.dtype:
                raise ValueError(name)
            if u.tobytes() != v.tobytes():
                delta[name] = float(np.max(np.abs(u.astype(float)-v.astype(float))))
    return dict(identical=not delta, changed_arrays=delta)


def audit(run):
    rows = [json.loads(x) for x in (run/"log.jsonl").read_text().splitlines()]
    cfg = read(run/"config.json")["values"]
    if not cfg["learner.targets.enabled"] or cfg["learner.optim.skip_grad_norm"] or len(rows)!=256:
        raise ValueError("Expected native action-target run")
    trace = []
    grads = read(run/"gradients.json")["rows"] if (run/"gradients.json").is_file() else None
    for i,r in enumerate(rows,1):
        t = r["task"]
        if t["native_update"]!=i or r["env_steps"]!=i*256 or r["update"]!=i-1:
            raise ValueError("Out of order log")
        obs = dict(update=i, decisions=r["env_steps"], starts=len(t["starts"]),
                   fit=r["critic_fit"][3], regression_loss=r["grad_norm"],
                   **{k:t[k] for k in ("wins","timeouts","hazards","early_decisions","saturation")})
        if grads is not None:
            g = grads[i-1]
            if g["update"]!=i or g["regression_loss"]!=r["grad_norm"]:
                raise ValueError("Regression loss differs from upstream metric")
            obs.update(g)
        trace.append(obs)
    stages = read(run/"curve/native-curve.json")["stages"]
    q = read("fixtures/h4-reset.json")["q"]
    inputs = np.float32([[r["gap"], q[1]-q[7],0,0] for r in stages[0]["fresh"]["rows"]])
    checks = []
    last = None
    for stage in stages:
        i = stage["update"]
        actor = run/f"ckpt/actor_{i:06d}.npz"
        if sha(actor)!=stage["actor_sha256"]:
            raise ValueError("Replayed actor mismatch")
        raw = load(run,i,raw=True)(inputs).reshape(-1)
        with np.load(actor) as z:
            mean,var = (z[f"actor/['obs_norm'][{k}]"] for k in range(2))
        checks.append(dict(update=i, fresh_wins=stage["fresh"]["successes"],
                           fresh_score=stage["fresh"]["average_score"], mean_raw=float(raw.mean()),
                           saturated_starts=int((abs(raw)>=1.).sum()), mean=mean.tolist(), var=var.tolist(),
                           mean_absolute_change=float(abs(raw-last).mean()) if last is not None else None))
        last = raw
    wins = [t["update"] for t in trace if t["wins"]]
    return dict(source=sha(run/"log.jsonl"), checks=checks, trace=trace, winning_updates=wins,
                negative_winning_updates=[i for i in wins if trace[i-1]["fit"]<0],
                negative_other_updates=sum(not t["wins"] and t["fit"]<0 for t in trace))


def build(out, replay=None):
    a = audit(BASE)
    lines = ["# Native h4 critic audit", "",
        "Each update covers 256 decisions. Fresh wins are measured on the original Jax2D panel. "
        "Saturation counts use the unclipped deterministic actor on those 32 opening observations.", "",
        "| Update | Fresh wins | Saturated starts | Mean raw output | Mean absolute output change |",
        "|---:|---:|---:|---:|---:|"]
    for c in a["checks"]:
        diff = c["mean_absolute_change"]
        change = "–" if diff is None else f"{diff:.4f}"
        lines.append(f'| {c["update"]} | {c["fresh_wins"]} | {c["saturated_starts"]} | {c["mean_raw"]:.4f} | {change} |')
    lines += ["", "## Training distribution", "",
              f'The post-fit statistic was negative on {len(a["negative_winning_updates"])} of '
              f'{len(a["winning_updates"])} updates with wins and {a["negative_other_updates"]} of '
              f'{256-len(a["winning_updates"])} other updates. It measures 1 − MSE / target variance '
              'on the same bootstrapped targets used for fitting. It cannot establish accuracy on new episodes.', "",
              "| Update | Wins | Starts | First 26 decisions | Post-fit statistic |", "|---:|---:|---:|---:|---:|"]
    for i in sorted(set(a["winning_updates"]) | {128,160,256}):
        t = a["trace"][i-1]
        lines.append(f'| {i} | {t["wins"]} | {t["starts"]} | {t["early_decisions"]} | {t["fit"]:.5f} |')
    for start in (145,153):
        count = sum(t["early_decisions"] for t in a["trace"][start-1:start+7])
        lines.extend(["", f"Updates {start}–{start+7} had {count} of 2,048 decisions in the opening 26 steps."])
    lines.extend(["", "In the pinned NablaPO trainer the action-target branch logs the third output of "
                  "`targets.make_update` as `grad_norm`. It is the mean regression loss. "
                  "The gradient skip threshold was disabled. The measurement wrapper records the action gradient "
                  "entering target construction and each actor parameter gradient entering Optax separately. "
                  "See [the audit plan](../../CRITIC_PLAN.md) and [all updates](metrics.json)."])
    data = dict(archived=a)
    if replay:
        data["replay"] = audit(replay)
        pairs = {p.name:compare(p,replay/"ckpt"/p.name) for p in sorted((BASE/"ckpt").glob("*.npz"))}
        data["checkpoint_comparison"] = pairs
        count = sum(r["identical"] for r in pairs.values())
        lines.extend(["","## Instrumented replay","",f"{count} of {len(pairs)} shared checkpoints matched bit for bit "
                      "across every array excluding metadata. Intermediate critics belong to the replay."])
    write(out/"metrics.json",data)
    (out/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("reports/critic-audit"))
    p.add_argument("--replay",type=Path)
    args = p.parse_args()
    build(args.out,args.replay)
