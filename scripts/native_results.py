"""Report frozen development curves and exposure across completed native trials."""
from pathlib import Path
import json
import time

import numpy as np
from playgrad.files import read, sha, write
from playgrad.inference import load
from scripts.phase2 import summarize, RATE


def describe(folder):
    audit=summarize(folder,{})
    run=folder/"task"
    trial=read(run/"trial.json")
    ppo=trial["method"]=="ppo"
    logs=read(run/"metrics.json") if ppo else [json.loads(row) for row in (run/"log.jsonl").read_text().splitlines()]
    assert len(logs)==trial["updates"] and trial["uninterrupted"]
    inputs=np.float32([.8075,3.725,0,0])
    table=[]
    for stage in read(run/"curve/native-curve.json")["stages"]:
        i=stage["update"]
        checkpoint=run/f"ckpt/actor_{i:06d}.npz"
        if stage["actor_sha256"]!=sha(checkpoint):
            raise ValueError("Actor drift")
        with np.load(checkpoint, allow_pickle=False) as weights:
            parameters=sum(v.size for k,v in weights.items() if k.startswith("actor/") and "net" in k)
        log=logs[i-1] if i else {}
        elapsed=log.get("elapsed_s" if ppo else "wall_s",0.)
        stage_info={k:{a:b for a,b in stage[k].items() if a!="rows"} for k in ("fresh","development")}
        predict=load(run,i,raw=True)
        starts=np.float32([[r["gap"],inputs[1],0,0] for r in stage["fresh"]["rows"]])
        raw=predict(starts)
        table.append(dict(update=i,decisions=log.get("env_steps",0),reported_s=elapsed,
                     fresh_start_saturation=float(np.mean(abs(raw)>=1)), **stage_info))
    predict=load(run,trial["updates"])
    for _ in range(8):
        predict(inputs)
    timings=[]
    for _ in range(5):
        begin=time.perf_counter()
        for _ in range(100):
            predict(inputs)
        timings.append((time.perf_counter()-begin)*10000)
    crossing=next((r for j,r in enumerate(table) if j>=2 and
                   all(x["fresh"]["successes"]>=26 for x in table[j-2:j+1])),None)
    return dict(run=folder.name,seed=trial["seed"],method=trial["method"],n=parameters,
                starts=trial["episodes_started"],early=trial["early_decisions"],
                initial_starts=trial["first_starts"],first_thrust=trial["first_thrust"],
                process_seconds=audit["process_seconds"],function_seconds=audit["seconds"],
                function_estimate=audit["execution_estimate"],cpu_median_us=float(np.median(timings)),
                threshold_decisions=crossing["decisions"] if crossing else None,
                curve=table)


def main():
    records=[describe(p.parent.parent.parent) for p in
             sorted(Path("reports/modal").glob("native-*/task/curve/native-curve.json"))]
    if not records:
        raise SystemExit("No completed scored native pilots")
    initial=[]
    for r in records:
        path=Path("reports/modal")/r["run"]/"task/ckpt/actor_000000.npz"
        with np.load(path,allow_pickle=False) as f:
            weights={k:f[k] for k in f if k.startswith("actor/")}
            if initial:
                for name in initial:
                    np.testing.assert_array_equal(weights[name],initial[name])
            else:
                initial=weights
        assert r["initial_starts"]==records[0]["initial_starts"]
    lines=["# Native h4 development comparison","",
           "The [protocol](native-protocol.md) fixes one seed per method. All methods started from identical actor arrays and reset IDs. These trials cannot estimate variation across training seeds.",
           "The table uses 32 fresh starts per checkpoint in original Jax2D. Effort is the mean sum of squared thrust over an episode. Saturation measures raw actor outputs at fresh starts. The final checkpoint is reported regardless of earlier peaks.",
           "", "| Run | Parameters | Episode starts | Early steps | L4 function s | Est. execution USD | CPU µs/action | Threshold steps |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        lines.append(f"| [{r['run']}](modal/{r['run']}/task/curve/native-curve.json) | {r['n']} | {r['starts']} | {r['early']} | "
                     f"{r['function_seconds']:.2f} | {r['function_estimate']:.4f} | {r['cpu_median_us']:.1f} | {r['threshold_decisions'] or 'censored'} |")
    for r in records:
        lines+=["",f"## {r['method']}","","| Decisions | Wins | Hazards | Timeouts | Return | Effort | Saturation |",
                "|---:|---:|---:|---:|---:|---:|---:|"]
        for point in r["curve"]:
            f=point["fresh"]
            lines.append(f"| {point['decisions']} | {f['successes']} | {f['hazards']} | {f['timeouts']} | "
                         f"{f['average_score']:.3f} | {f['average_effort']:.2f} | {point['fresh_start_saturation']:.1%} |")
    lines+=["","The development threshold requires three consecutive checkpoints at ≥26/32. Timing is the whole L4 function, including initialization, training and endpoint scoring. Offline evaluation uses the Mac. Trainer clocks have different compilation boundaries, so threshold times cannot be compared as worker times. Costs exclude startup and idle time. Latency uses a warm single-row NumPy actor and excludes simulation."]
    write("reports/native-results.json",records)
    Path("reports/native-results.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
