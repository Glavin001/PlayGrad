#!/usr/bin/env python3
"""Supply locally compiled executables only for matching sources and flags."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def provide(root, args):
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ("kernel","step"):
        info = json.loads((root/(name+".json")).read_text())
        if args[:-2] == info["flags"] and digest(Path(args[-1])) == info["source"]:
            binary = root/name
            if digest(binary) != info["sha256"]:
                raise ValueError("Damaged offline executable")
            destination = Path(args[-2])
            shutil.copyfile(binary, destination)
            destination.chmod(0o755)
            return name
    raise RuntimeError(f"Unprepared CUDA compilation requested: {args}")


if __name__ == "__main__":
    if sys.argv[1:] in (["--version"],["-V"]):
        os.execv("/usr/local/cuda/bin/nvcc", ["nvcc", *sys.argv[1:]])
    provide(Path(os.environ["PRECOMPILED"]), sys.argv[1:])
