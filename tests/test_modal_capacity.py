import pytest
from scripts.modal_capacity import reconcile
from scripts.modal_run import write

def test_reconcile_counts_completed_and_live(tmp_path):
    for index in range(30):
        folder = tmp_path/str(index)
        folder.mkdir()
        write(folder/"reservation.json",dict(reserved_usd=1))
        if index != 29:
            write(folder/"receipt.json",dict(protocol_violation=False))
    report=dict(as_of="offline",hourly_rows={"29":[{"cost_usd":"0.01"}]})
    assert not reconcile(tmp_path,report,1)["fits"]
    report["hourly_rows"].update({str(i):[{"cost_usd":"0.01"}] for i in range(3)})
    result=reconcile(tmp_path,report,2)
    assert result["fits"] and result["in_flight"]==1 and result["awaiting_billing"]==26
    assert result["committed_usd"]=="27.18" and result["proposed_total_usd"]=="29.18"
    assert not reconcile(tmp_path,report,3)["fits"]
    report["hourly_rows"]["1"]=[{"cost_usd":"NaN"}]
    with pytest.raises(ValueError):
        reconcile(tmp_path,report,1)


def test_partial_billing_stays_reserved(tmp_path):
    from scripts.billing_intervals import reconcile as split
    rec = {"start":"2026-12-27T14:00:00+00:00","cost_usd":"0.08"}
    folder = tmp_path/"job"
    folder.mkdir()
    write(folder/"reservation.json",dict(reserved_usd=1))
    write(folder/"receipt.json",dict(protocol_violation=False))
    write(folder/"terminal.json",dict(started_unix=1798383307,elapsed_seconds=400))
    data = dict(as_of="offline",hourly_rows={"job":[rec]})
    report = split(data,tmp_path)
    assert report["partial_hourly_rows"] == {"job":[rec]}
    assert reconcile(tmp_path,report,0)["awaiting_billing"] == 1
    data["hourly_rows"]["job"].append(dict(rec,start="2026-12-27T15:00:00+00:00"))
    assert reconcile(tmp_path,split(data,tmp_path),0)["posted_usd"] == "0.16"
