"""Stop the stock trainer through its public log callback after update zero."""

import json
import sys
from pathlib import Path

from nablapo.config import resolve, write_record
from nablapo.core.trainer import Trainer
from nablapo.tasks import registry

from playgrad.files import read
from scripts.official_bridge_task import CONFIG, OVERRIDES, ROOT, configs


def release():
    base, smoke, _ = configs()
    cfg = resolve(ROOT / CONFIG, OVERRIDES[:2])
    changes = {k for k, v in base.values.items() if cfg.values[k] != v}
    if (
        changes != {"task.family", "task.env"}
        or cfg.config.learner != smoke.config.learner
    ):
        raise ValueError(changes)
    if cfg.config.run.updates != 24414:
        raise ValueError("Unexpected bench budget")
    return cfg


class FirstLog(Exception):
    """Exit requested by the caller after logged update 0."""


def stop(line):
    print(line, flush=True)
    if line.startswith("{") and "update" in json.loads(line):
        raise FirstLog


def run(out):
    if out.exists():
        raise FileExistsError(out)
    cfg = release()
    write_record(cfg, out)
    task = registry.get(cfg.config.task.family)(cfg.config.task)
    try:
        Trainer(cfg.config, task, out, log=stop).run()
    except FirstLog:
        if read(out / "log.jsonl")["env_steps"] != 4096 or (out / "DONE").exists():
            raise RuntimeError(
                "Expected an external stop after exactly 4096 transitions"
            ) from None
        return
    raise RuntimeError("Trainer exited without reaching update 0")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
