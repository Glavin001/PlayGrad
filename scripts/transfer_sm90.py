"""Build one stock transfer model for Hopper with the release's default target flags."""

import os
import sys
import time
from pathlib import Path

import jax
import nablaengine
from nablaengine import jax_ffi

from playgrad.files import sha, write
from playgrad.levels import Level


def prepare(name):
    arch = "sm_90"
    if (
        name not in ("l/mjc_walker", "l/mjc_half_cheetah")
        or nablaengine.__version__ != "1.0.5"
        or os.environ["DK_ARCH"] != arch
    ):
        raise ValueError("Expected a supported stock Hopper transfer task")
    start = time.monotonic()
    plan = jax_ffi.build_plan(Level(name).model, [], arch)
    print("Compiling", name, arch, len(plan["units"]), "units", flush=True)
    path, built, key = jax_ffi._build(
        plan["units"],
        plan["defines"],
        arch,
        jax.ffi.include_dir(),
        plan["consts"],
        plan["unit_arch"] or None,
    )
    record = {
        "name": name,
        "arch": arch,
        "key": key,
        "library": Path(path).name,
        "sha256": sha(path),
        "built": built,
        "seconds": time.monotonic() - start,
        "scene": sha(Path("upstream/Kinetix/kinetix/levels") / (name + ".json")),
        "version": nablaengine.__version__,
        "forward_defines": plan["forward_defines"],
        "arch_flags": plan["arch_flags"],
    }
    write(Path("/cache") / (name + ".json"), record)
    print(record, flush=True)


if __name__ == "__main__":
    prepare(sys.argv[1])
