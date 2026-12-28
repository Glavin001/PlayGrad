"""Compile the regular Kinetix MJCF with the same 1.0.5 engine used by DMC."""
from pathlib import Path
import sys

import nablaengine
from playgrad.files import sha, write
from playgrad.levels import Level
from scripts.precompile import compile_model


def prepare(name):
    if nablaengine.__version__ != "1.0.5":
        raise RuntimeError("Use the pinned benchmark engine")
    level = Level(name)
    record = compile_model(name, level.model)
    record.update(version=nablaengine.__version__,
                  scene=sha(Path("upstream/Kinetix/kinetix/levels")/(name+".json")))
    write(Path("/cache")/(name+".json"), record)
    print(record, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        prepare(name)
