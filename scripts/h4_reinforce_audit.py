"""Compare the fixed pilot against existing panels. Read-only except the new JSON output."""
import argparse
import json
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from playgrad.physics import Thrust
from playgrad.inference import load
from scripts.h4_reinforce import SOURCE, VARIANTS, SIGMA, N, BUDGET, streams


def first_window(run, trial):
    """Replay the same Gaussian innovations using local MuJoCo and the archived initial actor."""
    variants = read(VARIANTS)
    ids, noise = streams(len(variants))
    sim, actor = Thrust(), load(SOURCE, 0, raw=True)
    states = [variants[i]["reset"] for i in ids[0]]
    trace = []
    with np.load(run/"samples.npz", allow_pickle=False) as samples:
        x, a = samples["obs"][:8*N], samples["raw"][:8*N]
    for t in range(8):
        sl = slice(t*N, (t+1)*N)
        q, v = (np.float32([s[k] for s in states]) for k in ("q", "v"))
        obs = np.column_stack([m[:, :2]-m[:, 6:8] for m in (q, v)])
        sampled = actor(obs)[:, 0] + SIGMA*noise[sl]
        if t == 0:
            np.testing.assert_array_equal(x[sl], obs)
            np.testing.assert_allclose(a[sl], sampled, rtol=0, atol=1e-7)
        thrust = np.clip((sampled+1)*.5, 0., 1.)
        trace.append(dict(decision=t+1, mujoco_mean_thrust=float(thrust.mean()),
                          jax2d_mean_thrust=float(np.mean(.5*(1.+a[sl]))),
                          max_abs_feature_error=np.abs(x[sl]-obs).max(0).tolist(),
                          max_abs_raw_error=float(abs(sampled-a[sl]).max())))
        states = [sim.step(s, [0, 0, 0, 0, power, 0]) for s, power in zip(states, thrust)]
    return dict(mujoco=float(np.mean([t["mujoco_mean_thrust"] for t in trace])),
                jax2d=trial["first_thrust"], archived_nablaengine=trial["archived_first_thrust"],
                trace=trace)


def audit(run):
    info, evaluation = (read(run/f"{k}.json") for k in ("training", "evaluation"))
    if read(run/"terminal.json")["status"] != "completed":
        raise ValueError("Incomplete run")
    panel = read(SOURCE/"curve/native-curve.json")
    if evaluation["reference"] != sha(SOURCE/"curve/native-curve.json"):
        raise ValueError("Source data changed")
    table = []
    for stage, source in zip(evaluation["stages"], panel["stages"], strict=True):
        if stage["actor_sha256"] != sha(run/f'ckpt/actor_{stage["update"]:06d}.npz'):
            raise ValueError("Changed checkpoint")
        rows, prior = [s["fresh"]["rows"] for s in (stage, source)]
        if [r["gap"] for r in rows] != [r["gap"] for r in prior]:
            raise ValueError("Mismatched starts")
        ours, theirs = [np.array([r["success"] for r in trials]) for trials in (rows, prior)]
        table.append(dict(decisions=stage["decisions"], fitted=stage["fitted_decisions"],
                          optimizer_steps=stage["optimizer_steps"], reinforce=int(ours.sum()),
                          nablapo=int(theirs.sum()), both=int((ours & theirs).sum()),
                          only_reinforce=int((ours & ~theirs).sum()), only_nablapo=int((theirs & ~ours).sum()),
                          neither=int((~ours & ~theirs).sum()),
                          score=stage["fresh"]["average_score"], effort=stage["fresh"]["average_effort"],
                          timeouts=stage["fresh"]["timeouts"], hazards=stage["fresh"]["hazards"]))
    batches = info["batches"]
    grad = [b["gradient_norm"] for b in batches if "gradient_norm" in b]
    source_starts = [idx for line in (SOURCE/"log.jsonl").read_text().splitlines()
                     for _, _, idx in json.loads(line)["task"]["starts"]]
    return dict(first_window=first_window(run, info), gradient_min=min(grad), gradient_max=max(grad),
                gradient_median=float(np.median(grad)), global_clipped=sum(g>1 for g in grad),
                padding=sum(b["padded_lanes"] for b in batches),
                unique_archived_starts=len(set(source_starts)),
                decisions_per_learner_s=BUDGET/info["elapsed_s"], fresh=table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output exists")
    write(args.out, audit(args.run))
