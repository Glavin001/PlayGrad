"""Verify a returned frozen score locally, then archive it beside the training results."""

import argparse
import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from playgrad.files import read, sha
from scripts.native_ppo_score import ATTEMPTS, CHECK, RUNTIME, SEED, source_record


def verify(directory, reports):
    receipt = read(directory / "receipt.json")
    plan = read(directory / "reservation.json")["plan"]
    spec = plan["official"]
    if (
        receipt["status"] != "completed"
        or receipt["returncode"] != 0
        or receipt["protocol_violation"]
        or (directory / "evaluation.json").is_symlink()
        or set(receipt["hashes"]) != {"terminal.json", "evaluation.json", "worker.log"}
        or any(sha(directory / k) != v for k, v in receipt["hashes"].items())
        or read(directory / "terminal.json")["status"] != "completed"
        or plan["jobs"][0]["check"] != CHECK
        or spec["check"] != CHECK
        or spec["updates"]
        or spec["decisions"]
    ):
        raise ValueError("Unverified score receipt")
    source = source_record(spec["source_run"], reports / "modal")
    training = read(reports / "modal" / source["source_run"] / "reservation.json")["plan"]["official"]
    if (plan["jobs"][0]["task"] != source["task"]
            or any(spec[k] != training[k] for k in RUNTIME)
            or read(directory / "cache.json") != {spec["library"]: spec["sha256"]}):
        raise ValueError("Simulator scene or runtime differs from training")
    data = read(directory / "evaluation.json")
    expected = {
        "source_run": source["source_run"],
        "training_receipt_sha256": source["training_receipt_sha256"],
        "update_sha256": source["training_update_sha256"],
        "effective_sha256": source["training_settings_sha256"],
        "task": source["task"],
        "level": source["task"],
        "profile": "matched",
        "check": CHECK,
        "backend": "nabla_cuda",
        "engine": "1.0.5",
        "platform": "NVIDIA L4",
        "key": spec["key"],
        "jax": "0.12.0.1",
        "attempts": ATTEMPTS,
        "evaluation_seed": SEED,
        "steps": 256,
        "dense_reward_scale": 0.1,
    }
    if any(data[k] != v for k, v in expected.items()) or any(
        spec[k] != v for k, v in source.items()
    ):
        raise ValueError("Mismatched training and simulator receipts")
    for actor, row in zip(source["actors"], data["checkpoints"], strict=True):
        if (
            any(row[k] != v for k, v in actor.items())
            or plan["files"][f"model-{actor['update']}.msgpack"] != actor["sha256"]
            or type(row["wins"]) is not int
            or not 0 <= row["wins"] <= ATTEMPTS
            or not math.isclose(
                row["wins"] / ATTEMPTS, row["episode_solve_rates"], abs_tol=1e-6
            )
            or not math.isfinite(row["episode_returns"])
            or not 1 <= row["episode_lengths"] <= 256
        ):
            raise ValueError("Invalid frozen checkpoint score")
    return data


def collect(name, ledger=Path("runs/modal-ledger"), reports=Path("reports")):
    if not re.fullmatch(r"kinetix-ppo-score-[0-9]{3}", name):
        raise ValueError("Expected a score job ID")
    src = ledger / name
    dst = reports / "modal" / name
    if src.is_symlink() or dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    files = {
        "app.json",
        "cache.json",
        "call.json",
        "launcher.json",
        "reservation.json",
        "receipt.json",
        "terminal.json",
        "evaluation.json",
        "worker.log",
    }
    if {p.name for p in src.iterdir()} != files or any(
        p.is_symlink() or not p.is_file() for p in src.iterdir()
    ):
        raise ValueError("Unexpected score files")
    with TemporaryDirectory(dir=dst.parent) as tmp:
        staged = Path(tmp) / name
        staged.mkdir()
        for fname in files:
            shutil.copyfile(src / fname, staged / fname)
            if sha(src / fname) != sha(staged / fname):
                raise ValueError("Archive copy changed")
        data = verify(staged, reports)
        panel = reports / "official/results" / data["source_run"] / "simulator.json"
        panel.parent.mkdir(parents=True, exist_ok=True)
        with panel.open("xb") as f:
            f.write((staged / "evaluation.json").read_bytes())
        if sha(panel) != sha(staged / "evaluation.json"):
            raise ValueError("Simulator result copy changed")
        staged.rename(dst)
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    panel = collect(parser.parse_args().name)
    print(panel, sha(panel))
