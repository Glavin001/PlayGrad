"""Register the Kinetix task in-process and call NablaPO's released training CLI."""
import json
import hashlib
import os
from pathlib import Path
import sys

from playgrad.files import read
from playgrad.transfer import FreeDiskTask, overrides, resolved_transfer
from scripts.official_nabla import CONFIG, ROOT, recipe, require, verify_records


def command(root, target, spec):
    from nablapo.config import resolve

    task = spec["task"]
    disk = os.environ.get("PLAYGRAD_CHECK") == "boundary-transfer"
    require(disk == ("contact_xml" in spec), "physics check mismatch")
    if disk:
        require(hashlib.sha256(FreeDiskTask.level(task).xml.encode()).hexdigest() == spec["contact_xml"],
                "contact model changed")
    result, protocol = resolved_transfer(task, root, free_disk=disk)
    require(spec["values"] == json.loads(json.dumps(result.values)) and spec["protocol"] == protocol
            and resolve(Path("recipe.toml")).values == recipe("cheetah-run", root)[0].values,
            "transfer source or effective configuration changed")
    return [sys.executable, "-m", "scripts.transfer_run", task, str(target/"bench")]


def verify_transfer(task, out, root=ROOT, *, free_disk=False):
    report = verify_records(task, out, *resolved_transfer(task, root, free_disk=free_disk))
    if free_disk:
        report["contact_xml"] = hashlib.sha256(FreeDiskTask.level(task).xml.encode()).hexdigest()
    engine = report["engine"]
    require(not engine["built"] and engine["engine"] == "forest", "unexpected device compilation or solver")
    report.update(scope="Kinetix task transfer with original bench learner, deterministic in-sample reset",
                  reset="canonical", protocol="bench_nominal", unique_starts=1)
    return report


def main():
    from playgrad.train_any import prepare

    prepare("--original" in sys.argv)  # full-precision copies unless the labelled baseline is requested
    from nablapo.cli.train import main as train

    task, out = [a for a in sys.argv[1:] if a != "--original"]
    root = Path("/work/upstream/NablaPO")
    require(read("official.json")["task"] == task, "wrong task")
    disk = os.environ.get("PLAYGRAD_CHECK") == "boundary-transfer"
    resolved_transfer(task, root, free_disk=disk)
    return train([str(root/CONFIG), "--out", out, "--set", *overrides(task, free_disk=disk)])


if __name__ == "__main__":
    sys.exit(main())
