"""Summarize archived policies and matched controls separately from the hand solution."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write

HERE = Path(__file__).resolve().parent
REPORTS = Path("reports")
JOB = "transfer-hopper-001"
HARD = "l/mjc_hopper"
EASY = HARD + "_easy"


def stats(q, commands):
    a = commands[:, :3]
    assert q.shape == (len(a)+1, 12) and np.max(np.abs(a)) <= 1
    rel = -np.diff(q[:, 2::3], axis=1)[:, ::-1]
    return dict(max_x=float(q[:,0].max()), min_y=float(q[:,1].min()),
                max_abs_joint_radians=np.abs(rel).max(axis=0).tolist(),
                motor_rms=np.sqrt(np.mean(a*a, axis=0)).tolist(),
                sign_changes=((a[1:]*a[:-1]) < 0).sum(axis=0).tolist())


def saved():
    source = REPORTS / "official/results" / JOB
    contacts = REPORTS / "official/families/contacts"
    poses = read(contacts / (JOB + ".json"))
    assert poses["moving_body_ids"] == [4,5,6,7]
    assert poses["original"] == sha(source / "native-curve.json")
    selection = read(source/"transfer-gap.json")["selection"]
    details = []
    for row, audit in zip(read(source/"native-curve.json")["rows"], poses["rows"], strict=True):
        u = row["update"]
        assert u == audit["update"] and row["actor"] == audit["actor"]
        trace = source/f"{u:06d}/native.npz"
        motion = contacts/JOB/f"{u:06d}.npz"
        assert sha(trace) == row["trajectory"] == audit["original"]["trajectory"]
        assert sha(motion) == audit["motion_sha256"] and row["event"] == audit["original"]["event"]
        if u:
            with np.load(trace) as data, np.load(motion) as states:
                details.append(dict(update=u, event=row["event"], steps=row["steps"],
                                    **stats(states["q"],data["actions"])))
    return dict(selection=selection, outcomes=Counter(r["event"] for r in details),
                max_x=max(r["max_x"] for r in details), original_by_update=details)


def compare():
    base = REPORTS / "positive-controls"
    assert sha(base/"actions.npz") == read(base/"selection.json")["actions_sha256"]
    hard, easy = (read(base/"original"/(name+".json")) for name in (HARD, EASY))
    with np.load(base/"actions.npz") as archive:
        np.testing.assert_array_equal(archive[HARD], archive[EASY])
        assert hard["actions_sha256"] == easy["actions_sha256"] == sha256(archive[HARD].tobytes()).hexdigest()
    assert max(hard["steps"]) < 256 and not any(hard["won"]) and max(hard["score"]) < 0
    winners = [dict(schedule=i, hard_hazard=hard["steps"][i], easy_goal=easy["steps"][i])
               for i, won in enumerate(easy["won"]) if won]
    assert all(r["hard_hazard"] < r["easy_goal"] for r in winners)
    return dict(commands=hard["actions_sha256"], hard_hazards=len(hard["steps"]), easy_wins=winners)


def summary():
    sfl = read(REPORTS/"kinetix_sfl_original.json")
    scores = {k:{name:v["wins_by_id"][name]["original"] for name in (HARD,EASY)}
              for k,v in sfl["agents"].items()}
    assert sha(HERE/"witness.npz") == read(HERE/"original.json")["witness_sha256"]
    with np.load(HERE/"witness.npz") as witness:
        motion = stats(witness["q"], witness["actions"])
    return dict(archived_sfl=dict(attempts_per_level=sfl["attempts_per_level"], goals=scores),
                archived_scripts=compare(), archived_ema=saved(), witness=motion)


if __name__ == "__main__":
    write(HERE/"audit.json", summary())
