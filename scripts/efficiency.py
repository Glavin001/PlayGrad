"""How much training each combination needs before it wins original Kinetix and keeps winning. Protocol: docs/stability-journal.md.

python -m scripts.efficiency RUN... [--speed SCENE=SECONDS_PER_UPDATE ...] [--starts FILE ...] [--out FILE]
RUN holds kinetix.json and ppo.json (PPO) or arm.json (NablaPO). --speed is NablaPO's measured time per update in a plain run.
"""
import argparse
import json
from pathlib import Path

import numpy as np

WINDOW = 4e6  # decisions that a sustained win must cover


def milestones(decisions, wins, window=WINDOW, share=.9):
    """(first win, sustained win) in decisions, or None. The window after a sustained win must lie inside the run."""
    d, w = np.asarray(decisions, float), np.asarray(wins, bool)
    first = float(d[w][0]) if w.any() else None
    for i in np.flatnonzero(w):
        if d[i] + window > d[-1]:
            break
        inside = w[(d >= d[i]) & (d <= d[i] + window)]
        if inside.mean() >= share:
            return first, float(d[i])
    return first, None


def curve_share(decisions, wins, limit):
    """Share of the first `limit` decisions during which the latest saved policy wins."""
    d, w = np.asarray(decisions, float), np.asarray(wins, float)
    edges = np.minimum(np.append(d, max(limit, d[-1])), limit)
    return float(np.sum(np.diff(edges) * w) / limit)


def read(run, speed, limit):
    k = json.loads((run / "kinetix.json").read_text())
    if (run / "ppo.json").exists():
        r = json.loads((run / "ppo.json").read_text())
        rows, step, method = k["mean"], r["decisions_per_update"], "PPO in " + {"jax2d": "Jax2D", "nabla": "NablaEngine"}[r["simulator"]]
        clock = {0: 0., **{h["update"]: h["seconds"] for h in r["history"]}}
        seconds, starts = [clock[x["update"]] for x in rows], k["starts"]
    else:
        r = json.loads((run / "arm.json").read_text())
        rows, step, method = k["ema"], r["transitions_per_update"], f"NablaPO in NablaEngine ({r['arm']})"
        rate = speed.get(k["scene"])
        seconds, starts = [x["update"] * rate if rate else None for x in rows], None
    d, w = np.array([x["update"] * step for x in rows]), np.array([x["event"] == 1 for x in rows])
    order = np.argsort(d)
    d, w, seconds, rows = d[order], w[order], [seconds[i] for i in order], [rows[i] for i in order]
    at = lambda x: None if x is None else seconds[int(np.flatnonzero(d == x)[0])]  # noqa: E731
    first, sustained = milestones(d, w)
    inside = d <= limit * 1.01
    out = dict(run=run.name, scene=k["scene"], method=method, seed=r["seed"], decisions=int(d[-1]), first=first, first_s=at(first),
               sustained=sustained, sustained_s=at(sustained), curve=curve_share(d, w, limit),
               wins_after=float(w[(d >= limit / 2) & inside].mean()), noisy_after=float(np.mean([x["noisy_goals"] for x, i, y in
               zip(rows, inside, d) if i and y >= limit / 2])), last_wins=bool(w[-1]), starts=starts)
    if "sampled" in k:
        out["sampled_after"] = float(np.mean([x["noisy_goals"] for x in k["sampled"] if limit / 2 <= x["update"] * step <= limit * 1.01]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--speed", nargs="*", default=[])
    p.add_argument("--starts", nargs="*", default=[], type=Path, help="unseen-start files of reference.stability_score")
    p.add_argument("--limit", type=float, default=2e7, help="common number of decisions")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    speed = {k: float(v) for k, v in (x.split("=") for x in a.speed)}
    rows = [read(r, speed, a.limit) for r in a.runs]
    seen = {Path(x["run"]).name: x for f in a.starts for x in json.loads(f.read_text())["rows"]}
    for r in rows:
        r["starts"] = r["starts"] or seen.get(r["run"])
    rows.sort(key=lambda r: (r["scene"], r["method"], r["seed"]))
    m = lambda x: "never" if x is None else f"{x / 1e6:.2f}M"  # noqa: E731
    s = lambda x: "" if x is None else f"{x:.0f}s"  # noqa: E731
    for r in rows:
        print(f"{r['scene'][2:]:18s} {r['method']:40s} s{r['seed']} first {m(r['first']):>7s} {s(r['first_s']):>5s} sustained {m(r['sustained']):>7s} "
              f"{s(r['sustained_s']):>5s} curve {r['curve']:.2f} second half {r['wins_after']:.2f} noisy {r['noisy_after']:.2f} "
              f"starts {r['starts']['goals'] if r['starts'] else '-'}/{r['starts']['starts'] if r['starts'] else '-'} "
              f"sampled {r.get('sampled_after', float('nan')):.2f}")
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
