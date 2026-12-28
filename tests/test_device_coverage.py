from pathlib import Path

import pytest

from playgrad.files import read
from scripts.device_coverage import classify, collect, totals


def test_all_kinetix_gpu_receipts_and_cameras():
    rows = collect()
    t = totals(rows)
    archive = read("reports/device/summary.json")
    assert archive == {"levels": rows, "totals": t}
    assert t["levels"] == t["executed"] == t["changed"] == 74
    assert t["rgb_frames"] == 666 and not t["warnings"]
    assert t["controls"] == 130 and t["verdicts"] == {"consistent":128, "unstable FD":2}
    assert {name for name, row in rows.items() if not row["sensitivity_check"]} == {
        "l/mjc_half_cheetah", "l/mjc_half_cheetah_easy"}
    assert t["scored"] == 74 and t["decisions"] == 19646
    assert t["entity_error"] == 0 and t["reward_error"] <= 1.e-5


def test_unstable_reference_must_remain_unresolved():
    folder = Path("reports/modal/kinetix-check-01/levels/l/mjc_half_cheetah")
    row = read(folder/"family.json")["sensitivities"][1]
    assert abs(row["fd"][0] - row["adjoint"]) < .001
    assert classify(row) == "unstable FD"
    with pytest.raises(ValueError, match="Derivative evidence changed"):
        classify(dict(row, reference=row["fd"][0], agrees=True))
    with pytest.raises(ValueError, match="Malformed derivative"):
        classify(dict(row, fd=[float("nan")]*3))


def test_half_cheetah_switches_retain_full_denominator():
    import numpy as np
    from playgrad.files import sha
    from playgrad.windows import HORIZONS, OBJECTIVES, measure
    root = Path("reports/modal/kinetix-check-fd")
    receipt = read(root/"receipt.json")
    assert receipt["status"] == "completed" and not receipt["protocol_violation"]
    for file, expected in receipt["hashes"].items():
        assert sha(root/file) == expected
    for name in ("l/mjc_half_cheetah","l/mjc_half_cheetah_easy"):
        path = root/"levels"/name
        report = read(path/"windows.json")
        assert not report["warnings"] and report["cache_hit"]
        assert sha(path/"references.npz") == report["arrays_sha256"]
        with np.load(path/"references.npz", allow_pickle=False) as arrays:
            sig = arrays["signature"][0,:,1:].reshape(400,2,-1)
            assert (sig[:,0] == -1).all()
            assert set(np.unique(sig[:,1])) == {-1,15,30}
            for h in HORIZONS:
                for target in OBJECTIVES:
                    key = f"{target}_{h}"
                    by_binding = report["windows"][key]["by_binding"]
                    for k, recorded in by_binding.items():
                        mask = arrays["bindings"] == int(k)
                        assert mask.sum() == 100
                        actual = measure(arrays[key+"_index"][mask], arrays[key+"_fd"][:,mask],
                                         arrays[key+"_ad"][mask], arrays[f"switch_{h}"][:,mask])
                        assert actual == recorded
                    if key == "selected_velocity_1":
                        assert sum(x["stable"] for x in by_binding.values()) == 38
                        assert sum(x["agreement"] for x in by_binding.values()) == 38
                    if h == 4:
                        assert all(x["stable"] == 0 for x in by_binding.values())
