from copy import deepcopy
import pytest

from playgrad.files import read
from scripts.window_inventory import materialize,verify


def test_portable_references(tmp_path):
    panel="reports/windows/s-panel.json"
    materialize(panel,tmp_path)
    materialize(panel,tmp_path)
    name="s/h4_thrust_aim"
    case=read(tmp_path/name/"windows.json")
    spec=read("reports/families.json")["levels"][name]
    groups=verify(case,name,spec)
    assert len(groups)==8
    assert groups["native_score_1"]["4"]["nonzero"]==0
    assert groups["native_score_4"]["4"]["nonzero"]==100
    for field,value in (("manifest","wrong"),("level","s/h0_weak_thrust"),("backend","nabla_cuda")):
        with pytest.raises(ValueError,match="Unverified"):
            verify(dict(case,**{field:value}),name,spec)
    missing=deepcopy(case)
    del missing["finite_differences"]["native_score_8"]["4"]
    with pytest.raises(ValueError,match="bindings"):
        verify(missing,name,spec)
    groups["native_score_16"]["4"]["samples"]=99
    with pytest.raises(ValueError,match="counts"):
        verify(case,name,spec)


def test_all_named_finite_differences():
    from scripts.window_inventory import inventory
    panel = inventory()
    assert panel == read("reports/windows/inventory.json")
    assert panel["complete"] == 74 and not panel["missing"] and not panel["adjoint"]
    assert len(panel["summary"]) == 8
    for measurements in panel["summary"].values():
        assert measurements["bindings"] == 130
        assert measurements["samples"] == 13000
    assert panel["summary"]["native_score_1"]["nonzero"] == 0
