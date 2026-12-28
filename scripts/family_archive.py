"""Resolve training and inference receipts without merging or editing either archive."""
from pathlib import Path
import shutil

from playgrad.files import read, sha, write
from scripts.official_nabla import require


def sources(train):
    receipt = read(train/"receipt.json")
    require(not receipt.get("protocol_violation"), "training deadline")
    if receipt["status"] == "completed":
        return train, receipt
    require(receipt["status"] == "timed_out", "incomplete job")
    replay = train.with_name(train.name.replace("transfer-", "frozen-", 1))
    second = read(replay/"receipt.json")
    plan = read(replay/"reservation.json")["plan"]
    from scripts.modal_run import check_frozen_source
    check_frozen_source(train.parent, plan)
    require(plan["official"]["source"] == train.name and second["status"] == "completed"
            and not second["protocol_violation"] and plan["jobs"][0]["check"] == "frozen-family",
            "unverified frozen evaluation")
    return replay, second


def receive(job, ledger=Path("runs/modal-ledger"), root=Path("reports/modal")):
    require(Path(job).name == job and job.startswith("transfer-"), "invalid source")
    train = ledger / job
    src, receipt = sources(train)
    require(src != train and sha(train/"receipt.json") == sha(root/job/"receipt.json"), "wrong parent receipt")
    for name, digest in receipt["hashes"].items():
        target = src / name
        require(target.resolve().is_relative_to(src.resolve()) and sha(target) == digest, "device output changed")
    dest = root/src.name
    if not dest.exists():
        shutil.copytree(src, dest)
    require({p.relative_to(src):sha(p) for p in src.rglob("*") if p.is_file()} ==
            {p.relative_to(dest):sha(p) for p in dest.rglob("*") if p.is_file()}, "frozen archive mismatch")
    sources(root/job)
    return dest


if __name__ == "__main__":
    import sys
    print(receive(sys.argv[1]))
