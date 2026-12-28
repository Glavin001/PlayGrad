from pathlib import Path
import pytest

from playgrad.files import read, sha, write
from scripts.verified_nvcc import provide
from scripts.modal_run import verified_inputs


def test_capabilities():
    for role, version in (("release", "1.0.5"), ("candidate","1.1.0")):
        report = read("reports/official/engine/"+role+"-capability.json")
        assert report["provenance"]["nablaengine"]["version"] == version
        assert report["pass"] and all(s["pass"] for s in report["sections"].values())
        assert set(report["sections"]) == {"fields","fixtures","kinematics","variants","limits"}
        assert not report["sections"]["fields"]["unclassified"]


def test_only_known_binaries_and_command_lines(tmp_path):
    source, exe, dest = tmp_path/"k.cu", tmp_path/"kernel", tmp_path/"out"
    source.write_text("source")
    exe.write_bytes(b"ELF")
    flags = ["-arch=sm_89","-o"]
    record = dict(source=sha(source),flags=flags,sha256=sha(exe))
    write(tmp_path/"kernel.json",record)
    write(tmp_path/"step.json",dict(record, source="different"))
    command = [*flags,str(dest),str(source)]
    assert provide(tmp_path,command) == "kernel" and sha(dest)==sha(exe)
    with pytest.raises(RuntimeError):
        provide(tmp_path,["-O0", *command])
    exe.write_bytes(b"other")
    with pytest.raises(ValueError):
        provide(tmp_path,command)
    source.write_text("changed")
    with pytest.raises(RuntimeError):
        provide(tmp_path,command)


def test_two_signed_libraries(tmp_path):
    job = dict(check="engine-quick")
    libs = {}
    for key in ("a","b"):
        name = f"libdk_g1_sm_89_{key*20}.so"
        (tmp_path/name).write_bytes(b"\x7fELF\x02\x01"+bytes(12)+b"\x3e\x00")
        libs[name]=sha(tmp_path/name)
    write(tmp_path/"official.json", dict(libraries=libs))
    assert len(verified_inputs(tmp_path,tmp_path,job))==2
    (tmp_path/name).write_bytes(b"bad")
    with pytest.raises(ValueError):
        verified_inputs(tmp_path,tmp_path,job)


def test_archived_forest_release():
    root = Path("reports/modal/engine-quick-001")
    receipt = read(root / "receipt.json")
    assert receipt["status"] == "completed" and not receipt["protocol_violation"]
    assert "evaluation.json" in receipt["hashes"]
    for path, expected in receipt["hashes"].items():
        assert sha(root / path) == expected
    report = read(root / "evaluation.json")
    assert report["revision"] == "8050a65daa71fbbcfe84b1b74d85443c2db960fa"
    assert report["complete"] and report["passed"] == [
        "env", "step_mf_s0", "gradient_G0", "robots_apollo", "capability"
    ]
    gradient = read(root / "quick/gradient_G0.json")
    assert gradient["engine"] == "forest" and gradient["pass"] and gradient["gated_groups"] == ["G0"]
    assert not read(root / "quick/step_mf_s0.json")["failures"]
    assert not read(root / "quick/robots_apollo.json")["failed"]
    assert read(root / "quick/capability.json")["pass"]
