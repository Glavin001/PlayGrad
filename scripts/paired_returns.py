"""Do eight-decision returns rank adjacent saved policies like complete returns? See docs/research/retention.md.

python -m scripts.paired_returns JOB [JOB ...] [--root DIR] [--out FILE]
Reads the paired deterministic episodes of each job. CPU only, no simulator.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write

GAMMA, WINDOW = .99, 8  # the release learner
EVENTS = ("goal", "hazard", "timeout")


def split(rewards, gamma=GAMMA, window=WINDOW):
    """(short, tail): from every decision, the discounted sum of the next `window` rewards of the same
    episode, and the rest. short + tail is the complete discounted return of the recorded episode."""
    r = np.asarray(rewards, np.float64)
    full = np.zeros(len(r) + 1)
    for t in range(len(r) - 1, -1, -1):
        full[t] = r[t] + gamma * full[t + 1]
    end = np.minimum(np.arange(len(r)) + window, len(r))
    tail = gamma ** (end - np.arange(len(r))) * full[end]
    return full[:-1] - tail, tail


def episode(rewards, event, score):
    if event not in EVENTS:
        raise ValueError(event)
    if abs(float(np.sum(rewards, dtype=np.float64)) - score) > 1e-5:
        raise ValueError("Rewards do not add up to the recorded score")
    short, tail = split(rewards)
    return dict(event=event, steps=len(rewards), score=float(score), short=float(short[0]), tail=float(tail[0]),
                complete=float(short[0] + tail[0]), censored=event == "timeout",
                # Decisions whose window contains the last reward, the only ones that see a goal or a hazard.
                sees_end=min(WINDOW, len(rewards)) / len(rewards))


def order(a, b, tolerance=1e-6):
    """Sign of the change from a to b. 0 below the float32 noise of the recorded rewards."""
    return 0 if abs(b - a) <= tolerance else int(np.sign(b - a))


def job(root, name):
    feedback = root / "reports/modal" / name / "feedback"
    scores = root / "reports/official/results" / name
    native = {r["update"]: r for r in read(feedback / "result.json")["rows"]}
    saves = []
    for u, row in sorted(native.items()):
        ref = read(scores / f"{u:06d}/native.json")
        path = scores / f"{u:06d}/native.npz"
        if ref["actor"] != row["actor"] or sha(path) != ref["trajectory"]:
            raise ValueError(f"Unpaired or changed episode at update {u}")
        with np.load(feedback / f"{u:06d}.npz") as z, np.load(path) as o:
            saves.append(dict(update=u, actor=row["actor"], engine=episode(z["rewards"], row["event"], row["score"]),
                              original=episode(o["rewards"], ref["event"], ref["score"])))
    pairs = []
    for a, b in zip(saves, saves[1:]):
        for side in ("engine", "original"):
            x, y = a[side], b[side]
            pairs.append(dict(updates=[a["update"], b["update"]], simulator=side, events=[x["event"], y["event"]],
                              kind=("retained" if y["event"] == "goal" else "lost") if x["event"] == "goal" else
                              "gained" if y["event"] == "goal" else "no win",
                              engine_also_failed=b["engine"]["event"] != "goal",
                              short=order(x["short"], y["short"]), complete=order(x["complete"], y["complete"])))
    return dict(job=name, saves=saves, pairs=pairs)


def table(results):
    yield "| Job | Simulator | Kind of change | Pairs | Short return ties | Same ranking | Opposite ranking |"
    yield "|---|---|---|--:|--:|--:|--:|"
    for r in results:
        for side in ("engine", "original"):
            for kind in ("retained", "lost", "gained", "no win"):
                p = [x for x in r["pairs"] if x["simulator"] == side and x["kind"] == kind]
                if p:
                    tie = sum(x["short"] == 0 for x in p)
                    same = sum(x["short"] == x["complete"] != 0 for x in p)
                    yield f"| {r['job']} | {side} | {kind} | {len(p)} | {tie} | {same} | {sum(x['short'] == -x['complete'] != 0 for x in p)} |"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    results = [job(a.root, j) for j in a.jobs]
    print("\n".join(table(results)))
    if a.out:
        write(a.out, dict(gamma=GAMMA, window=WINDOW, results=results))
    else:
        print(json.dumps([[s["update"], *(s[k][f] for k in ("engine", "original") for f in ("event", "short", "complete"))]
                          for r in results for s in r["saves"]]).replace("], [", "],\n["))
