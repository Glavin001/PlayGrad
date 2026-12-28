"""Selection tests use known data and synthetic counts only. No new evaluation seed draws."""

import numpy as np
import pytest

from playgrad.files import read, sha
from scripts import h4_select as selection
from reference import h4_selected as original


def test_earliest_stage_including_initialization_and_tied_final():
    counts = [0]*257
    assert selection.peak(counts) == dict(update=0, wins=0, ties=257, final_wins=0)
    counts[125] = counts[256] = 31
    assert selection.peak(counts) == dict(update=125, wins=31, ties=2, final_wins=31)
    with pytest.raises(ValueError):
        selection.peak(counts[:-1])
    with pytest.raises(ValueError):
        selection.peak([33]*257)
    for bad in [("lr",92), ("nablapo",95)]:
        with pytest.raises(ValueError):
            selection.paths(*bad)


def test_account_for_every_existing_development_snapshot():
    pick = selection.select("nablapo", 92)
    assert (pick["update"], pick["wins"], pick["final_wins"], pick["ties"]) == (130, 32, 17, 1)
    assert pick["checkpoint_sha256"] == sha(pick["checkpoint"])
    assert np.isfinite(original.actor(pick)(np.float32([1., 3.725, 0., 0.]))).all()


def test_lock_requires_all_nine_distinct_runs(monkeypatch):
    def select(method, seed):
        return dict(method=method, seed=seed, first_starts=[seed])
    monkeypatch.setattr(selection, "select", select)
    entries = selection.build()["selections"]
    assert len(entries) == 9
    assert {(p["method"],p["seed"]) for p in entries} == {
        (m,s) for m in ("nablapo","ppo","shac") for s in (92,93,94)}
    monkeypatch.setattr(selection, "select", lambda method, seed: dict(first_starts=[method]))
    with pytest.raises(ValueError, match="reset"):
        selection.build()


def test_lock_rejects_overwrite_drift_and_access_before_verification(tmp_path, monkeypatch):
    path = tmp_path/"selected.json"
    monkeypatch.setattr(selection, "LOCK", path)
    monkeypatch.setattr(original.np.random, "PCG64", lambda seed: pytest.fail("premature draw"))
    with pytest.raises(ValueError, match="Missing lock"):
        original.confirm("unset")
    selection.publish(path, {"selections":[]})
    with pytest.raises(FileExistsError):
        selection.publish(path, {})
    with pytest.raises(ValueError, match="wrong expected digest"):
        original.confirm("invalid")
    monkeypatch.setattr(selection, "build", lambda: {"selections":["different"]})
    with pytest.raises(ValueError, match="drift"):
        original.confirm(sha(path))


def test_changed_source_data_is_ineligible(tmp_path, monkeypatch):
    run, known = selection.paths("nablapo",92)
    data = read(known)
    data["stages"][3]["snapshot_sha256"] = "changed"
    selection.publish(tmp_path/"panel.json", data)
    monkeypatch.setattr(selection, "paths", lambda method,seed:(run,tmp_path/"panel.json"))
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        selection.select("nablapo",92)


def test_duplicate_physical_positions_skipped_without_drawing_a_seed():
    class Synthetic:
        source = iter([original.GAPS[0], .4, .4 + 1.e-9, *np.linspace(.1, .3, 99)])
        def uniform(self, low, high):
            assert (low,high)==(.55,1.55)
            return next(self.source)
    panel, skipped = original.extra_starts(Synthetic())
    assert skipped == 2 and len(np.unique(panel)) == 100


def test_pairing_uses_identical_gap_order_and_equal_seed_weights():
    results = []
    for m, method in enumerate(selection.METHODS):
        for seed in selection.SEEDS:
            rows = [dict(variant=i,gap=i,success=(m <= i < m+seed-90)) for i in range(100)]
            results.append(dict(seed=seed,method=method,
                                outcomes=dict(successes=sum(r["success"] for r in rows),rows=rows)))
    report = original.paired(results)
    assert report["by_method"]["ppo"] == dict(wins=[2,3,4],mean_success=.03)
    assert report["paired"][0]["only_first"] == [0]
    assert report["paired"][0]["only_second"] == [2]
    results[-1]["outcomes"]["rows"][0]["gap"] = -1
    with pytest.raises(ValueError,match="Different starts"):
        original.paired(results)
