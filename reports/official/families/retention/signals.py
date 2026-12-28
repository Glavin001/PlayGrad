"""Compare only information logged before the current save with the next saved outcome."""
from pathlib import Path
import json
from statistics import mean
import sys

from playgrad.files import read, sha, write

BASE = Path(__file__).resolve().parent


def inspect(path):
    report = read(path)
    job = Path("reports/modal")/report["run"]
    bench = job/"bench"
    receipt = read(job/"receipt.json")["hashes"]
    assert all(sha(bench/file) == receipt["bench/"+file] for file in ("log.jsonl","config.json"))
    cfg = read(bench/"config.json")["values"]
    assert cfg["learner.targets.enabled"] and cfg["learner.window.cot_clip"] == 0
    assert cfg["task.env"] == report["task"] and cfg["eval.actor"] == "ema"
    assert cfg["learner.targets.clip"] == 3 and cfg["run.seed"] == 0
    logs = [json.loads(line) for line in (bench/"log.jsonl").read_text().splitlines()]
    size = cfg["learner.num_envs"]*cfg["learner.window.horizon"]
    every = cfg["run.log_every"]
    for i,r in enumerate(logs):
        assert r["update"] == i*every and r["env_steps"] == (r["update"]+1)*size
        assert len(r["clip_stats"]) == len(r["dq_rms"]) == (every if i else 1)
        assert r["rew_mean"] == r["rew/reward"]
    gradient = [row for log in logs for row in log["clip_stats"]]
    delta = [row for log in logs for row in log["dq_rms"]]
    assert len(gradient) == logs[-1]["update"]+1
    assert all(r[:2]==[0,0] and len(r)==6 for r in gradient)
    scores = [r for r in report["episodes"] if r["network"]==r["normalization"]]
    assert scores[0]["network"] == 0 and len(scores)==len(report["actors"])
    series = []
    for previous,cur,nxt in zip(scores,scores[1:],scores[2:]):
        start,u,end = [s["network"] for s in (previous,cur,nxt)]
        assert u <= len(gradient)
        # Index u is generated AFTER the save at u. Do not use that row.
        prior = [r for r in logs if start <= r["update"] < u]
        assert prior[-1]["update"] == ((u-1)//every)*every and start < u < end
        segment = gradient[start:u]
        last = prior[-1]
        series.append(dict(update=u, following=end, current=cur["event"], following_event=nxt["event"],
                           last_log_index=last["update"], reward=last["rew_mean"],
                           estimated_return=-last["actor_loss"], postfit=last["critic_fit"][3],
                           nonfinite=sum(x[5] for x in segment), mean_clipped=mean(x[2] for x in segment),
                           mean_large=mean(x[4] for x in segment), mean_action_change=mean(delta[start:u]),
                           mean_reward=mean(r["rew_mean"] for r in prior),
                           mean_estimate=mean(-r["actor_loss"] for r in prior)))
    return dict(source=sha(path), log=sha(bench/"log.jsonl"), task=report["task"], series=series)


def summary():
    records = [inspect(p) for p in sorted(BASE.glob("*.json")) if p.stem not in {"branch","signals"}]
    assert len(records)==7 and len({r["task"] for r in records})==7
    print("task, current win, following loss, last sample, reward, estimated return, post-fit, clip, >100x, nonfinite")
    cases = []
    for record in records:
        for r in record["series"]:
            if r["current"] != "goal":
                continue
            cases.append(r)
            if r["following_event"] != "goal":
                print(record["task"], *(r[k] for k in ("update","following","last_log_index",
                      "reward","estimated_return","postfit","mean_clipped","mean_large","nonfinite")))
    signals = {}
    for key in ("reward","estimated_return","postfit","mean_reward","mean_estimate"):
        table = {label: dict(negative=sum(r[key]<0 for r in group), cases=len(group))
                 for label,group in (("loss",[r for r in cases if r["following_event"]!="goal"]),
                                     ("retained",[r for r in cases if r["following_event"]=="goal"]))}
        print(key,table)
        signals[key] = table
    return dict(script=sha(__file__), records=records, counts=signals)


if __name__ == "__main__":
    dest = BASE/"signals.json"
    result = summary()
    if sys.argv[1:] == ["--check"]:
        assert read(dest) == result
    else:
        write(dest,result)
