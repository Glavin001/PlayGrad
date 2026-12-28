"""Compile the upstream box primitive for two model names with the same full physics."""

import time
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj

from playgrad import families
from playgrad.files import read, sha, write

NAMES = ("l/mjc_half_cheetah", "l/mjc_half_cheetah_easy")
STAGED = Path("runs/half-cheetah")
CACHE = Path("runs/cache-half-cheetah")


def primitive(level):
    """Change only the named fresh model's box narrow phase via the MuJoCo flag."""
    if level.level_id not in NAMES:
        raise ValueError(level.level_id)
    root = ET.fromstring(level.xml)
    ET.SubElement(root.find("option"), "flag", nativeccd="disable")
    ET.indent(root)
    level.xml = ET.tostring(root, encoding="unicode")
    level.model = mj.MjModel.from_xml_string(level.xml)
    if int(level.model.opt.disableflags) != int(mj.mjtDisableBit.mjDSBL_NATIVECCD):
        raise ValueError("Expected only nativeccd=disable")
    return level


def validate(directory):
    from playgrad.levels import Level

    meta = read(directory / "manifest.json")
    if set(meta["files"]) != {"case.json", "model.xml"} or meta["variant"] != "nativeccd=disable":
        raise ValueError("Invalid diagnostic model")
    for name, checksum in meta["files"].items():
        if sha(directory / name) != checksum:
            raise ValueError(name)
    case = read(directory / "case.json")
    level = primitive(Level(case["level"], scene=case["scene"]))
    info = meta["info"]
    if (
        level.xml != (directory / "model.xml").read_text()
        or level.reset() != case["reset"]
        or families.digest(level.xml) != info["xml_sha256"]
        or families.digest(level.scene) != info["scene_sha256"]
        or families.inputs(level)[0] != info["active"]
    ):
        raise ValueError("Model and package disagree")
    return level, case, info


def main():
    from scripts.precompile import compile_plan

    previous = None
    for name in NAMES:
        start = time.monotonic()
        source = Path("/families") / name
        level, _, _, old = families.unpack(source)
        primitive(level)
        info, plan = families.model_info_with_plan(level)
        forward = plan["units"][plan["forward_unit"] + ".cu"]
        if (
            info["warnings"]
            or info["target"]["engine"] != "1.1.0"
            or "#define BOX_BOX_CCD 0" not in forward
        ):
            raise ValueError("Wrong generator or collision dispatch")
        if old["library_signature"] == info["library_signature"] or old["active"] != info["active"]:
            raise ValueError("Expected distinct signature and same controls")
        dest = Path("/cases") / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "case.json").write_bytes((source / "case.json").read_bytes())
        (dest / "model.xml").write_text(level.xml)
        write(
            dest / "manifest.json",
            {
                "variant": "nativeccd=disable",
                "original": sha(source / "manifest.json"),
                "files": {key: sha(dest / key) for key in ("model.xml", "case.json")},
                "info": info,
            },
        )
        validate(dest)
        if previous and previous["model"]["library_signature"] != info["library_signature"]:
            raise ValueError("Expected shared physics")
        library = compile_plan(name, plan, start)
        if previous and (previous["library"]["key"] != library["key"] or library["built"]):
            raise ValueError("Unexpected second library")
        previous = {
            "completed": True,
            "level": name,
            "actual_backend": "nvcc",
            "manifest_sha256": sha(dest / "manifest.json"),
            "library": library,
            "model": info,
            "sha256": sha(Path("/cache") / library["library"]),
        }
        write(Path("/cache") / name / "family.json", previous)
        print(library, flush=True)


if __name__ == "__main__":
    main()
