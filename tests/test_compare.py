import copy
import pytest
from playgrad import runtime
from playgrad.compare import comparison,idle


def test_preview_preserves_parent_and_wait():
    task=runtime.THRUST
    s=runtime.reset(task)
    snapshot=copy.deepcopy(s)
    high=[0,0,0,0,.25,0]
    low=[0,0,0,0,.1,0]
    a=comparison(task,s,high,low)
    b=comparison(task,s,low,high)
    assert s==snapshot
    assert a["selected"]==b["comparison"] and a["delta"]==-b["delta"]
    slope,=a["slopes"]
    assert slope["status"]=="stable" and abs(slope["derivative"])>1e-6
    assert comparison(task,s,idle(task))["slopes"][0]["status"]=="clamp boundary"
    with pytest.raises(ValueError):
        comparison(task,dict(s,terminated=True),high)


def test_player_inspection():
    for task in runtime.TASKS:
        if task.startswith("player1/"):
            state=runtime.reset(task)
            result=comparison(task,state,idle(task))
            assert result["delta"]==0
            if task in (runtime.AIM,runtime.AIM2D):
                assert all(abs(row["derivative"])>0 for row in result["slopes"])
