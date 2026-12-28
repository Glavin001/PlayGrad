"""CPU checks for the isolated box-contact diagnostic. No CUDA initialization."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from playgrad.families import model_info_with_plan
from playgrad.files import read, sha
from playgrad.levels import Level
from scripts.half_cheetah import DEST, DEVICE, FD, generated, standalone
from scripts.half_cheetah_primitive import NAMES, primitive


def test_two_boxes_require_no_scene_or_training():
    # Repeat with freshly generated source for only two boxes, independently of the full model.
    result = standalone((DEST / "floor_foot.xml").read_text())
    example = read(DEST / "audit.json")["same_pose"]["example"]
    assert result["boxes"] == example["boxes"]
    assert result["mujoco"] == result["primitive"] == 2
    assert max(result["mujoco_distances"]) < 0
    assert result["needs_epa"] and result["attach_zero"] and result["epa_face"] == -1
    assert result["normal_squared"] == 0 and result["native_ccd"] == 0
    assert len(np.unique(np.array(result["triangle"])[:, :2], axis=0)) == 1
    assert result["horizontal_offsets_f32_ulp"]["2"] == [2, 1, 2]


def test_tapes_match_source_and_report():
    audit = read(DEST / "audit.json")
    poses = audit["same_pose"]
    probes = audit["reset_probes"]
    assert sha(DEVICE / "decisions.npz") == poses["decisions_sha256"]
    assert sha(FD / "references.npz") == probes["references_sha256"]
    with np.load(DEVICE / "decisions.npz") as z:
        assert poses["totals"]["queries"] == z["active_pairs"].shape[0] * 4
        ex = poses["example"]
        assert not z["active_pairs"][ex["row"], ex["substep"], 0, ex["foot"]]
        np.testing.assert_array_equal(
            z["poses"][ex["row"], ex["substep"] - 1, ex["foot"], :2], ex["boxes"][1][:2]
        )
    with np.load(FD / "references.npz") as z:
        assert int(z["switch_1"].any(axis=0).sum()) == probes["gpu_signature"]["switches_any"]
    assert probes["primitive"] == probes["mujoco"]
    assert poses["totals"]["primitive_multiplicity_disagree"] == 0


def test_box_variant_changes_dispatch_only():
    preflight = read(DEST / "preflight.json")
    original = read(DEST / "audit.json")
    assert len({b["sha256"] for b in preflight["builds"]}) == 1
    for name, build, report in zip(
        NAMES, preflight["builds"], preflight["cpu_results"], strict=True
    ):
        level = Level(name)
        info, _ = generated(level)
        assert info["library_signature"] == original["signature"]
        xml = level.xml
        assert level.model.opt.disableflags == 0
        primitive(level)
        assert level.model.opt.disableflags == mj.mjtDisableBit.mjDSBL_NATIVECCD
        root = ET.fromstring(level.xml)
        option = root.find("option")
        option.remove(option.find("flag"))
        assert ET.canonicalize(ET.tostring(root), strip_text=True) == ET.canonicalize(
            xml, strip_text=True
        )
        variant, plan = model_info_with_plan(level)
        assert variant == build["model"]
        assert variant["library_signature"] != info["library_signature"]
        assert "#define BOX_BOX_CCD 0" in plan["units"][plan["forward_unit"] + ".cu"]
        assert build["level"] == report["level"] == name
        assert (
            report["finite_differences"]
            == read(Path("reports/windows") / name / "windows.json")["finite_differences"]
        )
    with pytest.raises(ValueError):
        primitive(Level("s/h4_thrust_aim"))
