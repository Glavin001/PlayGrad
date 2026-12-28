"""Independently recompute the aggregate from the archived device measurements."""
from pathlib import Path
import numpy as np
import pytest

from playgrad.files import read, sha
from scripts.window_report import gather, summarize, validate_arrays


def test_all_default_models_and_controls():
    rows = gather()
    totals = summarize(rows)
    assert read("reports/windows/device.json") == dict(levels=rows, missing=[], totals=totals)
    assert set(rows) == set(read("locks/inventory.json")["kinetix"])
    assert len(rows) == 74 and len(totals) == 8
    assert all(r["bindings"] == 130 and r["samples"] == 13000 for r in totals.values())
    # A score before distance has been initialized cannot demonstrate gradient flow.
    assert totals["native_score_1"]["nonzero"] == 0
    assert totals["native_score_1"]["numeric_gate"] == 0
    # Keep the default solver failures even after testing an alternate collision primitive.
    for suffix in ("", "_easy"):
        row = rows[f"l/mjc_half_cheetah{suffix}"]
        assert row["run"] == "kinetix-check-fd"
        assert row["windows"]["selected_velocity_1"]["by_binding"]["1"]["stable"] == 11


def test_reject_stale_directions_or_postselected_references(tmp_path):
    name = "s/h4_thrust_aim"
    folder = Path("reports/modal/windows-001/levels") / name
    data = read(folder/"windows.json")
    case = read("reports/families.json")["levels"][name]
    with np.load(folder/"references.npz") as src:
        arrays = dict(src)
    out = tmp_path/"tampered.npz"
    for field in ("direction", "selected_velocity_1_index"):
        altered = arrays[field].copy()
        altered.flat[0] += 1
        np.savez(out, **{**arrays, field:altered})
        with pytest.raises(AssertionError):
            validate_arrays(out, dict(data, arrays_sha256=sha(out)), case["active"], case["probes"])
