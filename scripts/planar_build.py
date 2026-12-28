"""Prepare and offline-compile a bounded planar probe from a verified family package."""
import argparse
from pathlib import Path

from playgrad.families import model_info, unpack
from playgrad.files import read, sha, write
from playgrad.planar import PlanarLevel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    parser.add_argument("planar", type=Path)
    parser.add_argument("--compile", type=Path)
    args = parser.parse_args()
    level, case, _, _ = unpack(args.package)
    candidate = PlanarLevel(level.level_id, scene=case["scene"])
    manifest = args.planar/"manifest.json"
    data = dict(level=level.level_id, original=sha(args.package/"manifest.json"),
                info=model_info(candidate))
    if args.compile:
        from scripts.families_gpu import prepare_build
        stored = read(manifest)
        if (stored["level"] != data["level"] or stored["original"] != data["original"]
                or stored["info"]["library_signature"] != data["info"]["library_signature"]):
            raise ValueError("Mismatched free-motion model")
        library = prepare_build(candidate, stored["info"])
        write(args.compile/"family.json", dict(completed=True, actual_backend="nvcc",
              manifest_sha256=sha(manifest), level=level.level_id, model=data["info"], library=library))
    else:
        write(manifest, data)


if __name__ == "__main__":
    main()
