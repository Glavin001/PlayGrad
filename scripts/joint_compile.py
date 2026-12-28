"""Build the two archived joint models with only their planar constraints removed."""

import shutil
import sys
from pathlib import Path

from playgrad.files import read, sha, write
from scripts.boundary_compile import xml_hash

SOURCES = {"s/h2_one_wheel_car": "transfer-wheel-001", "m/arm_left": "transfer-arm-001"}
MODELS = ("stock", "coupled")


def build_model(task, mode):
    from playgrad.levels import Level
    from playgrad.planar import PlanarLevel

    if task not in SOURCES or mode not in MODELS:
        raise ValueError("Expected a registered jointed scene")
    return (Level if mode == "stock" else PlanarLevel)(task)


def compile_joint(task):
    import nablaengine

    from playgrad.levels import Level
    from playgrad.planar import PlanarLevel
    from scripts.precompile import compile_model

    if nablaengine.__version__ != "1.0.5" or task not in SOURCES:
        raise ValueError("Wrong transfer setup")
    root = Path("/cache")
    prior = Path("/prior")
    old = read(prior / (task + ".json"))
    original = prior / old["library"]
    if original.parent != prior or {original.name: sha(original)} != read("/prior.json"):
        raise ValueError("Incorrect source binary")
    shutil.copyfile(original, root / original.name)
    for label in MODELS:
        # Generate the same XML without allocating JAX runtime buffers under QEMU.
        cls = Level if label == "stock" else PlanarLevel
        level = cls.__new__(cls)
        Level.__init__(level, task)
        record = compile_model(task, level.model)
        if (label == "stock") != (record["library"] == original.name):
            raise ValueError("Unexpected model reuse")
        record.update(
            version=nablaengine.__version__,
            xml=xml_hash(level),
            mode=label,
            sha256=sha(root / record["library"]),
            scene=sha(Path("upstream/Kinetix/kinetix/levels") / (task + ".json")),
        )
        write(root / (task + "-" + label + ".json"), record)
        print(record, flush=True)


if __name__ == "__main__":
    compile_joint(sys.argv[1])
