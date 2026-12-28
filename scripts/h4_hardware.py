"""Compare H4 hardware and contact controls without treating snapshots as independent."""
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts.modal_run import check_boundary_control
from scripts.official_nabla import require
from scripts.transfer_drift import rows

BASE = "transfer-h4-001"
DISK = "transfer-h4-disk-001"
CONTROL = "transfer-h4-matched-001"
MODAL = Path("reports/modal")


def load_trial(name):
    task, bench, scores, checkpoints = rows(name)
    result = read(bench.parent/"evaluation.json")
    require(task == result["task"] == "s/h4_thrust_aim" and result["seed"] == 0
            and result["unique_starts"] == 1 and result["updates"] == 24414
            and result["actor_sha256"] == checkpoints[-1]["actor_sha256"]
            and result["config_sha256"] == sha(bench/"config.resolved.toml"), "Incompatible H4 trial")
    require(read(scores/"verified.json") == result, "Unverified actor")
    receipt = read(bench.parent/"receipt.json")
    require(not receipt["protocol_violation"] and receipt["status"] == "completed", "Incomplete control")
    return bench, scores, checkpoints


def compare(left, right):
    a, tape_a, refs = load_trial(left)
    b, tape_b, observations = load_trial(right)
    values = [read(trial/"config.json")["values"] for trial in (a,b)]
    require(values[0].keys() == values[1].keys() and len(values[0]) == 166, "Setting keys changed")
    differences = [key for key in values[0] if values[0][key] != values[1][key]]
    require(differences == (["task.family"] if right == DISK else []), "Learner mismatch")
    data = []
    for old, new in zip(refs, observations, strict=True):
        update = old["update"]
        require(new["update"] == update and new["decisions"] == old["decisions"], "Cadence mismatch")
        path = f"ckpt/actor_{update:06d}.npz"
        with np.load(a/path) as x, np.load(b/path) as y:
            fields = set(x.files) - {"__meta__"}
            require(fields == set(y.files) - {"__meta__"} and len(fields) == 10, "Unexpected state fields")
            same = all(x[k].shape == y[k].shape and x[k].dtype == y[k].dtype
                       and x[k].tobytes() == y[k].tobytes() for k in fields)
        tape = f"{update:06d}/native.npz"
        with np.load(tape_a/tape) as x, np.load(tape_b/tape) as y:
            require(set(x.files) == set(y.files) == {"actions","observations","rewards"}, "Unexpected tape")
            replay = all(np.array_equal(x[k],y[k]) for k in x.files)
        data.append(dict(update=update, decisions=old["decisions"], identical_policy=same,
                         identical_replay=replay, events=[r["outcome"] for r in (old,new)],
                         native_scores=[r["score"] for r in (old,new)]))
    require(len(data) == 22 and data[0]["update"] == 0
            and data[0]["identical_policy"] and data[0]["identical_replay"], "Different initialization")
    return dict(runs=[left, right], different_settings=differences, checkpoints=data,
                identical_policies=sum(r["identical_policy"] for r in data),
                identical_replays=sum(r["identical_replay"] for r in data),
                changed_events=sum(r["events"][0]!=r["events"][1] for r in data))


def audit():
    plan = read(MODAL/CONTROL/"reservation.json")["plan"]
    check_boundary_control(MODAL, plan)
    for name in (CONTROL, DISK):
        require(read(MODAL/name/"receipt.json")["gpu"] == "L40S", "Unmatched GPU class")
    return dict(hardware=compare(BASE,CONTROL), contact=compare(CONTROL,DISK))


if __name__ == "__main__":
    result = audit()
    write("reports/official/contact-parity/hardware.json", result)
    for label, record in result.items():
        print(label, {k:v for k,v in record.items() if k != "checkpoints"})
