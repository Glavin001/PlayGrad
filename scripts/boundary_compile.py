"""Compile the H4 boundary model with the pinned 1.0.5 engine and verify stock reuse."""

import hashlib
import shutil
from pathlib import Path

from playgrad.files import read, sha, write

TASK = "s/h4_thrust_aim"
MODELS = ("baseline", "free")


def build_model(label):
    from playgrad.boundary import boundary_model
    from playgrad.levels import Level

    if label not in MODELS:
        raise ValueError(label)
    return Level(TASK) if label == "baseline" else boundary_model(TASK)


def xml_hash(level):
    return hashlib.sha256(level.xml.encode()).hexdigest()


def main():
    import nablaengine

    from scripts.precompile import compile_model

    if nablaengine.__version__ != "1.0.5":
        raise RuntimeError("Expected benchmark release 1.0.5")
    cache = Path("/cache")
    prior = Path("/prior")
    stock = read(prior / (TASK + ".json"))
    original = prior / stock["library"]
    if original.parent != prior or {original.name: sha(original)} != read("/prior.json"):
        raise RuntimeError("Wrong original H4 library")
    shutil.copyfile(original, cache / original.name)
    for label in MODELS:
        level = build_model(label)
        record = compile_model(label, level.model)
        if (label == "baseline") != (record["library"] == original.name):
            raise RuntimeError("Unexpected binary key")
        record.update(
            xml=xml_hash(level),
            version=nablaengine.__version__,
            task=TASK,
            sha256=sha(cache / record["library"]),
        )
        write(cache / (label + ".json"), record)
        print(record, flush=True)


if __name__ == "__main__":
    main()
