"""Describe the full-window learning-rate trial without pooling independent simulator runs."""
from pathlib import Path
import argparse
from itertools import groupby
from statistics import mean

from playgrad.files import read, sha, write


def summary(run,panel):
    stages = read(panel)["stages"]
    trial = read(run/"trial.json")
    if trial["decisions"]!=65536 or not trial["uninterrupted"] or len(stages)!=257:
        raise ValueError("Incomplete pilot")
    wins = []
    for u,stage in enumerate(stages):
        expected = run/"ckpt"/(f"full_{u:06d}.npz" if u else "actor_000000.npz")
        if stage["update"]!=u or stage["snapshot_sha256"]!=sha(expected) or stage["fresh"]["trials"]!=32:
            raise ValueError("Inconsistent original evaluation")
        wins.append(stage["fresh"]["successes"])
    streaks = [len(list(streak)) for good,streak in groupby(wins[1:],lambda w:w>=26) if good]
    return dict(panel_sha256=sha(panel),final=wins[-1],mean=mean(wins[1:]),zero=wins[1:].count(0),
                longest=max(streaks,default=0),peak=max(wins[1:]),grid=wins[::32],
                learner_s=trial["train_seconds"],episodes=trial["episodes_started"],
                early_decisions=trial["early_decisions"])


def compare(other,panel,out):
    base = Path("reports/modal/critic-replay-001/task")
    config = read(base/"config.json")["values"]
    candidate = read(other/"config.json")["values"]
    storage = {"run.ckpt_every":1, "run.full_ckpt_every":256}
    if config["learner.targets.lr"]!=.003 or candidate!={**config,**storage,"learner.targets.lr":.0006}:
        raise ValueError("Unexpected difference beyond the rate and snapshot hooks")
    # The new hook captures the live world at every light save. Both archives
    # must actually contain all 256 trained states despite the hook change.
    for root in (base,other):
        if not all((root/f"ckpt/full_{u:06d}.npz").is_file() for u in range(1,257)):
            raise ValueError("Incomplete full checkpoint history")
    from scripts.critic_metrics import compare as match
    name="ckpt/actor_000000.npz"
    if not match(base/name,other/name)["identical"]:
        raise ValueError("Unmatched initial actor")
    rows = {"storage_settings":{k:[config[k],candidate[k]] for k in storage},
            "0.003":summary(base,Path("reports/critic-audit/dense.json")),
            "0.0006":summary(other,panel)}
    write(out,rows)
    print(rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run","panel","out"):
        p.add_argument(k,type=Path)
    args = p.parse_args()
    compare(args.run,args.panel,args.out)
